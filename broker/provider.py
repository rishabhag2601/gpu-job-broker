"""A fake cloud provider driven by the simulated clock.

Behaviour (from the exercise):
- launch_node can raise CapacityUnavailable, and failures come in bursts:
  each launch has a small chance to start an "outage" that lasts 10-45 minutes,
  and every launch during an outage fails.
- A launched node becomes ready after 4-8 minutes; ~3% never become ready and
  are reported as failed 15 minutes after launch.
- At most MAX_NODES nodes alive at once.

The broker never sees the hidden outcome of a launch. It learns about it only
through poll(now), which returns the ready / failed events that are due.
"""
import random

from .models import MAX_NODES, NODE_TYPES


class CapacityUnavailable(Exception):
    pass


class FakeProvider:
    def __init__(self, seed=1, outage_start_prob=0.03, outage_minutes=(10, 45),
                 dead_prob=0.03, boot_minutes=(4, 8), dead_after=15):
        self.rng = random.Random(seed)
        self.outage_start_prob = outage_start_prob
        self.outage_minutes = outage_minutes
        self.dead_prob = dead_prob
        self.boot_minutes = boot_minutes
        self.dead_after = dead_after
        self.outage_until = -1.0
        self.counter = 0
        # node id -> {"type", "launched_at", "alive", "event": [time, kind] or None}
        self.nodes = {}

    def alive_count(self):
        return sum(1 for n in self.nodes.values() if n["alive"])

    def launch_node(self, node_type, now):
        if node_type not in NODE_TYPES:
            raise ValueError(f"unknown node type {node_type}")
        if now < self.outage_until:
            raise CapacityUnavailable("provider outage")
        if self.rng.random() < self.outage_start_prob:
            self.outage_until = now + self.rng.uniform(*self.outage_minutes)
            raise CapacityUnavailable("provider outage started")
        if self.alive_count() >= MAX_NODES:
            raise CapacityUnavailable("node quota reached")
        self.counter += 1
        node_id = f"n-{self.counter}"
        if self.rng.random() < self.dead_prob:
            event = [now + self.dead_after, "failed"]
        else:
            event = [now + self.rng.uniform(*self.boot_minutes), "ready"]
        self.nodes[node_id] = {"type": node_type, "launched_at": now,
                               "alive": True, "event": event}
        return node_id

    def terminate_node(self, node_id, now):
        node = self.nodes[node_id]
        node["alive"] = False
        node["event"] = None

    def next_event_time(self):
        times = [n["event"][0] for n in self.nodes.values() if n["event"]]
        return min(times) if times else None

    def poll(self, now):
        """Return [(time, node_id, "ready" | "failed")] due at or before now."""
        due = []
        for node_id, n in self.nodes.items():
            if n["event"] and n["event"][0] <= now:
                t, kind = n["event"]
                due.append((t, node_id, kind))
                n["event"] = None
                if kind == "failed":
                    n["alive"] = False
        return sorted(due)

    # --- persistence ---
    def to_dict(self):
        version, internal, gauss = self.rng.getstate()
        return {
            "rng": [version, list(internal), gauss],
            "settings": [self.outage_start_prob, list(self.outage_minutes),
                         self.dead_prob, list(self.boot_minutes), self.dead_after],
            "outage_until": self.outage_until,
            "counter": self.counter,
            "nodes": self.nodes,
        }

    @classmethod
    def from_dict(cls, d):
        p, om, dp, bm, da = d["settings"]
        prov = cls(outage_start_prob=p, outage_minutes=tuple(om), dead_prob=dp,
                   boot_minutes=tuple(bm), dead_after=da)
        version, internal, gauss = d["rng"]
        prov.rng.setstate((version, tuple(internal), gauss))
        prov.outage_until = d["outage_until"]
        prov.counter = d["counter"]
        prov.nodes = d["nodes"]
        return prov
