"""The Job Broker: queue, placement, node lifecycle, idle reaper.

Everything runs on a simulated clock (minutes). Nothing sleeps: advance(to)
jumps from one event to the next.

Events in our own heap: (time, seq, kind, ref)
  job_end  - replay only: a job reaches its actual_minutes
  reap     - check whether an idle node has been idle for idle_minutes
  retry    - launch backoff has expired, try launching again
Provider events (node ready / node failed) come from provider.poll().
Handlers check current state before acting ("lazy deletion"), so a stale
event (e.g. a reap for a node that got new work) is simply ignored.
"""
import heapq
import math
from dataclasses import asdict

from .models import (MAX_NODES, NODE_TYPES, PRIORITY_RANK, VALID_GPUS, Job,
                     Node)
from .provider import CapacityUnavailable, FakeProvider

MAX_BACKOFF = 16  # minutes


class BrokerError(ValueError):
    pass


class Broker:
    def __init__(self, provider=None, idle_minutes=10, isolate_teams=True,
                 node_choice="demand"):
        self.provider = provider or FakeProvider()
        self.idle_minutes = idle_minutes
        self.isolate_teams = isolate_teams      # security: one team per node
        self.node_choice = node_choice          # "demand" | "smallest" | "largest"
        self.now = 0.0
        self.jobs = {}
        self.nodes = {}
        self.keys = {}                          # idempotency key -> job id
        self.events = []
        self.seq = 0
        self.job_counter = 0
        self.backoff = 0                        # current backoff in minutes
        self.launch_blocked_until = -1.0

    # ------------------------------------------------------------------ API
    def submit(self, team, gpus, est_minutes, priority="normal", key=None,
               actual_minutes=None, outcome="succeeded"):
        if key is not None and key in self.keys:
            return self.jobs[self.keys[key]]        # same key -> same job
        if gpus not in VALID_GPUS:
            raise BrokerError(f"gpus must be one of {VALID_GPUS}")
        if priority not in PRIORITY_RANK:
            raise BrokerError(f"priority must be one of {list(PRIORITY_RANK)}")
        if est_minutes <= 0:
            raise BrokerError("est_minutes must be positive")
        if not team:
            raise BrokerError("team is required")
        self.job_counter += 1
        job = Job(id=f"j-{self.job_counter}", team=team, gpus=gpus,
                  est_minutes=est_minutes, priority=priority,
                  submitted_at=self.now, key=key,
                  actual_minutes=actual_minutes, outcome=outcome)
        self.jobs[job.id] = job
        if key is not None:
            self.keys[key] = job.id
        self.schedule()
        return job

    def cancel(self, job_id):
        job = self._job(job_id)
        if job.state in ("queued", "running"):
            self._finish(job, "cancelled")
            self.schedule()
        return job          # cancelling a finished job is a no-op

    def complete(self, job_id, ok=True):
        """Report that a running job finished (used by the HTTP API)."""
        job = self._job(job_id)
        if job.state != "running":
            raise BrokerError(f"job {job_id} is {job.state}, not running")
        self._finish(job, "succeeded" if ok else "failed")
        self.schedule()
        return job

    def advance(self, to):
        """Move the simulated clock forward to `to`, handling every event on the way."""
        if to < self.now:
            raise BrokerError("time cannot go backwards")
        while True:
            t_own = self.events[0][0] if self.events else math.inf
            t_prov = self.provider.next_event_time()
            t_prov = math.inf if t_prov is None else t_prov
            t = min(t_own, t_prov)
            if t > to:
                break
            self.now = max(self.now, t)
            if t_prov <= t_own:
                for _, node_id, kind in self.provider.poll(t):
                    self._on_node_event(node_id, kind)
            else:
                _, _, kind, ref = heapq.heappop(self.events)
                self._on_event(kind, ref)
            self.schedule()
        self.now = to
        self.schedule()

    def run_until_idle(self, limit=10**7):
        """Replay helper: keep advancing until no events are left."""
        while self.now < limit:
            t_own = self.events[0][0] if self.events else math.inf
            t_prov = self.provider.next_event_time()
            t = min(t_own, math.inf if t_prov is None else t_prov)
            if t == math.inf:
                break
            self.advance(t)

    def queue(self):
        """Queued jobs in the order the scheduler will consider them."""
        team_gpus = self._team_gpus()
        return sorted((j for j in self.jobs.values() if j.state == "queued"),
                      key=lambda j: self._order(j, team_gpus))

    def alive_nodes(self):
        return [n for n in self.nodes.values() if n.state in ("booting", "ready")]

    # ----------------------------------------------------------- scheduling
    def _order(self, job, team_gpus):
        # 1. priority  2. fairness: team with fewer GPUs in use first  3. FIFO
        return (PRIORITY_RANK[job.priority], team_gpus.get(job.team, 0),
                job.submitted_at, int(job.id[2:]))

    def _team_gpus(self):
        """GPUs each team holds right now (running or reserved on a booting node)."""
        team_gpus = {}
        for j in self.jobs.values():
            if j.node_id and j.state in ("queued", "running"):
                team_gpus[j.team] = team_gpus.get(j.team, 0) + j.gpus
        return team_gpus

    def schedule(self):
        team_gpus = self._team_gpus()
        waiting = [j for j in self.jobs.values()
                   if j.state == "queued" and j.node_id is None]
        waiting.sort(key=lambda j: self._order(j, team_gpus))
        for job in waiting:
            node = self._find_node(job)
            if node is None:
                node = self._launch_for(job)
            if node is None:
                continue        # stays queued; smaller jobs behind it may still fit
            self._reserve(job, node)
            team_gpus[job.team] = team_gpus.get(job.team, 0) + job.gpus

    def _find_node(self, job):
        """Best fit: the ready-or-booting node with the least spare room that fits."""
        best = None
        for n in self.alive_nodes():
            if n.free_gpus < job.gpus:
                continue
            if self.isolate_teams and n.team != job.team:
                continue
            # prefer ready nodes, then the tightest fit
            rank = (n.state != "ready", n.free_gpus)
            if best is None or rank < best[0]:
                best = (rank, n)
        return best[1] if best else None

    def _node_type_for(self, job):
        """Which node type to launch for this job.

        smallest: the smallest type that fits the job.
        largest:  always gpu-l, pack jobs onto it.
        demand:   the smallest type that fits everything this team has waiting
                  (capped at 8). With only 10 nodes allowed, node *count* is the
                  bottleneck in a burst, so a team with a backlog gets a bigger
                  node; a lone job still gets a small, cheap one.
        """
        if self.node_choice == "largest":
            return "gpu-l"
        need = job.gpus
        if self.node_choice == "demand":
            need = sum(j.gpus for j in self.jobs.values()
                       if j.team == job.team and j.state == "queued" and j.node_id is None)
            need = max(job.gpus, min(need, 8))
        fitting = [t for t, (g, _) in NODE_TYPES.items() if g >= need]
        return min(fitting, key=lambda t: NODE_TYPES[t][0])

    def _launch_for(self, job):
        if self.now < self.launch_blocked_until:
            return None
        if len(self.alive_nodes()) >= MAX_NODES and not self._free_a_slot():
            return None
        node_type = self._node_type_for(job)
        try:
            node_id = self.provider.launch_node(node_type, self.now)
        except CapacityUnavailable:
            # Exponential backoff: 1, 2, 4, 8, 16, 16... minutes.
            self.backoff = min(MAX_BACKOFF, max(1, self.backoff * 2))
            self.launch_blocked_until = self.now + self.backoff
            self._push(self.launch_blocked_until, "retry", None)
            return None
        self.backoff = 0
        node = Node(id=node_id, type=node_type, team=job.team, launched_at=self.now)
        self.nodes[node_id] = node
        return node

    def _free_a_slot(self):
        """At the node limit: give up the longest-idle node (any team) so new work can run."""
        idle = [n for n in self.nodes.values() if n.state == "ready" and not n.jobs]
        if not idle:
            return False
        self._terminate(min(idle, key=lambda n: n.idle_since))
        return True

    def _reserve(self, job, node):
        job.node_id = node.id
        node.jobs.append(job.id)
        node.used_gpus += job.gpus
        node.idle_since = None
        if node.state == "ready":
            self._start(job)
        # on a booting node the job starts when the node becomes ready

    def _start(self, job):
        job.state = "running"
        job.started_at = self.now
        if job.actual_minutes is not None:
            self._push(self.now + job.actual_minutes, "job_end", job.id)

    def _finish(self, job, state):
        if job.node_id and job.id in self.nodes[job.node_id].jobs:
            node = self.nodes[job.node_id]
            node.jobs.remove(job.id)
            node.used_gpus -= job.gpus
            if job.state == "queued":
                job.node_id = None      # was only reserved on a booting node
            self._maybe_idle(node)
        job.state = state
        job.ended_at = self.now

    def _maybe_idle(self, node):
        if node.state == "ready" and not node.jobs:
            node.idle_since = self.now
            self._push(self.now + self.idle_minutes, "reap", node.id)

    def _terminate(self, node):
        self.provider.terminate_node(node.id, self.now)
        node.state = "terminated"
        node.ended_at = self.now

    # --------------------------------------------------------------- events
    def _push(self, t, kind, ref):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, ref))

    def _on_event(self, kind, ref):
        if kind == "job_end":
            job = self.jobs[ref]
            if job.state == "running":          # may have been cancelled already
                self._finish(job, job.outcome)
        elif kind == "reap":
            node = self.nodes[ref]
            if (node.state == "ready" and not node.jobs and node.idle_since is not None
                    and self.now - node.idle_since >= self.idle_minutes - 1e-9):
                self._terminate(node)
        # "retry": nothing to do, schedule() runs after every event

    def _on_node_event(self, node_id, kind):
        node = self.nodes.get(node_id)
        if node is None or node.state != "booting":
            return
        if kind == "ready":
            node.state = "ready"
            node.ready_at = self.now
            for job_id in node.jobs:
                self._start(self.jobs[job_id])
            self._maybe_idle(node)
        else:  # never became ready: put its jobs back in the queue
            node.state = "dead"
            node.ended_at = self.now
            for job_id in node.jobs:
                self.jobs[job_id].node_id = None
            node.jobs = []
            node.used_gpus = 0

    def _job(self, job_id):
        if job_id not in self.jobs:
            raise KeyError(job_id)
        return self.jobs[job_id]

    # ---------------------------------------------------------- persistence
    def to_dict(self):
        return {
            "config": {"idle_minutes": self.idle_minutes,
                       "isolate_teams": self.isolate_teams,
                       "node_choice": self.node_choice},
            "now": self.now, "seq": self.seq, "job_counter": self.job_counter,
            "backoff": self.backoff, "launch_blocked_until": self.launch_blocked_until,
            "keys": self.keys,
            "events": [list(e) for e in self.events],
            "jobs": [asdict(j) for j in self.jobs.values()],
            "nodes": [asdict(n) for n in self.nodes.values()],
            "provider": self.provider.to_dict(),
        }

    @classmethod
    def from_dict(cls, d):
        b = cls(provider=FakeProvider.from_dict(d["provider"]), **d["config"])
        b.now, b.seq, b.job_counter = d["now"], d["seq"], d["job_counter"]
        b.backoff, b.launch_blocked_until = d["backoff"], d["launch_blocked_until"]
        b.keys = d["keys"]
        b.events = [tuple(e) for e in d["events"]]
        heapq.heapify(b.events)
        b.jobs = {j["id"]: Job(**j) for j in d["jobs"]}
        b.nodes = {n["id"]: Node(**n) for n in d["nodes"]}
        return b
