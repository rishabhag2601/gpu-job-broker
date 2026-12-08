"""Cost report: GPU-hours and cost per team for a time window.

Attribution rule:
- Each node is owned by one team (the team it was launched for).
- busy cost: a job pays for its share of the node while it runs
  (job GPUs / node GPUs x node price x minutes).
- idle cost: everything else the node is billed for (booting, waiting for the
  reaper, empty GPUs on a partly used node, the 10-minute minimum, dead
  launches) goes to the node's owning team.
Why: the owning team's demand caused the node to exist, so they are the
accountable party Finance asked for. Idle is reported separately so it is
visible and the platform team can tune the reaper.
"""
from collections import defaultdict

from .models import MIN_BILLED_MINUTES


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def cost_report(broker, start=0.0, end=None):
    end = broker.now if end is None else end
    teams = defaultdict(lambda: {"gpu_hours": 0.0, "busy_cost": 0.0,
                                 "idle_cost": 0.0, "jobs_started": 0})
    jobs_by_node = defaultdict(list)
    for job in broker.jobs.values():
        if job.started_at is not None and job.node_id:
            jobs_by_node[job.node_id].append(job)

    for node in broker.nodes.values():
        node_end = node.ended_at if node.ended_at is not None else broker.now
        rate = node.price / 60  # per minute
        node_cost = rate * _overlap(node.launched_at, node_end, start, end)
        lifetime = node_end - node.launched_at
        if node.ended_at is not None and lifetime < MIN_BILLED_MINUTES \
                and start <= node.ended_at < end:
            node_cost += rate * (MIN_BILLED_MINUTES - lifetime)   # minimum charge

        busy_total = 0.0
        for job in jobs_by_node[node.id]:
            job_end = job.ended_at if job.ended_at is not None else broker.now
            minutes = _overlap(job.started_at, job_end, start, end)
            busy = rate * minutes * job.gpus / node.gpus
            busy_total += busy
            t = teams[job.team]
            t["busy_cost"] += busy
            t["gpu_hours"] += job.gpus * minutes / 60
            if start <= job.started_at < end:
                t["jobs_started"] += 1
        teams[node.team]["idle_cost"] += node_cost - busy_total

    out = {}
    for team, t in sorted(teams.items()):
        total = t["busy_cost"] + t["idle_cost"]
        out[team] = {k: round(v, 4) for k, v in t.items()}
        out[team]["total_cost"] = round(total, 4)
    total = sum(t["total_cost"] for t in out.values())
    idle = sum(t["idle_cost"] for t in out.values())
    return {"window": [start, end], "teams": out,
            "total_cost": round(total, 2), "idle_cost": round(idle, 2),
            "idle_share": round(idle / total, 3) if total else 0.0}
