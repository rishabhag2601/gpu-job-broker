"""Replay 01a_trace.csv through the simulator.

    python -m broker.replay                 # our policy + alternatives
    python -m broker.replay --seeds 5

Data problems found in the trace and what we do:
- 15 timestamps have a non-UTC offset (+01:00, -07:00): converted to UTC.
- 15 rows are out of order: rows are sorted by UTC time.
- 14 rows are exact duplicates of another row (same second, team, sizes,
  outcome): treated as a client retry of the same submission and dropped.
  (The trace has no client key, so an exact duplicate is the best signal.)
- 1 row asks for 3 GPUs: rounded up to 4 (no node has 3; jobs get >= asked).
- 1 row asks for 16 GPUs: rejected, no node type can ever hold it.
- actual_minutes is often far from the estimate (up to 48x): the scheduler
  never reads it, only the simulated clock does.
"""
import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime, timezone

from .broker import Broker
from .cost import cost_report
from .models import VALID_GPUS
from .provider import FakeProvider

TRACE = os.path.join(os.path.dirname(__file__), "..", "data", "01a_trace.csv")


def parse_time(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def load_trace(path=TRACE):
    rows, seen = [], set()
    issues = defaultdict(int)
    with open(path) as f:
        raw = list(csv.DictReader(f))
    prev = None
    for r in raw:
        t = parse_time(r["submitted_at"])
        if not r["submitted_at"].endswith("Z"):
            issues["non_utc_timestamp_converted"] += 1
        if prev and t < prev:
            issues["out_of_order"] += 1
        prev = t
        gpus = int(r["gpus"])
        sig = (t, r["team"], gpus, r["estimated_minutes"], r["actual_minutes"],
               r["priority"], r["outcome"])
        if sig in seen:
            issues["duplicate_dropped"] += 1
            continue
        seen.add(sig)
        if gpus not in VALID_GPUS:
            bigger = [g for g in VALID_GPUS if g >= gpus]
            if not bigger:
                issues[f"rejected_{gpus}_gpus"] += 1
                continue
            issues[f"rounded_{gpus}_to_{bigger[0]}_gpus"] += 1
            gpus = bigger[0]
        rows.append({"t": t, "team": r["team"], "gpus": gpus,
                     "est": float(r["estimated_minutes"]),
                     "actual": float(r["actual_minutes"]),
                     "priority": r["priority"], "outcome": r["outcome"]})
    rows.sort(key=lambda r: r["t"])
    return rows, dict(issues)


def percentile(values, p):
    """Nearest-rank percentile."""
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(p / 100 * len(s) + 0.5)) - 1))
    return s[k]


def replay(rows, seed=1, **policy):
    broker = Broker(provider=FakeProvider(seed=seed), **policy)
    t0 = rows[0]["t"]
    for i, r in enumerate(rows):
        broker.advance((r["t"] - t0).total_seconds() / 60)
        broker.submit(r["team"], r["gpus"], r["est"], r["priority"], key=f"row-{i}",
                      actual_minutes=r["actual"], outcome=r["outcome"])
    broker.run_until_idle()
    waits = defaultdict(list)
    for j in broker.jobs.values():
        waits[j.team].append(j.started_at - j.submitted_at)
    return broker, waits


def summarise(broker, waits):
    report = cost_report(broker)
    teams = {}
    for team in sorted(waits):
        w = waits[team]
        teams[team] = {"jobs": len(w),
                       "p50": round(percentile(w, 50), 1),
                       "p90": round(percentile(w, 90), 1),
                       "p99": round(percentile(w, 99), 1),
                       "max": round(max(w), 1),
                       "cost": report["teams"].get(team, {}).get("total_cost", 0.0),
                       "idle_cost": report["teams"].get(team, {}).get("idle_cost", 0.0)}
    all_w = [x for w in waits.values() for x in w]
    return {"teams": teams,
            "all": {"p50": round(percentile(all_w, 50), 1),
                    "p90": round(percentile(all_w, 90), 1),
                    "p99": round(percentile(all_w, 99), 1),
                    "within_10_min": round(sum(x <= 10 for x in all_w) / len(all_w), 3)},
            "total_cost": report["total_cost"], "idle_share": report["idle_share"],
            "nodes_launched": len(broker.nodes),
            "dead_launches": sum(n.state == "dead" for n in broker.nodes.values())}


POLICIES = {
    "ours: team-isolated, node sized to team backlog, reaper N=10": {},
    "alt: smallest node that fits the job": {"node_choice": "smallest"},
    "alt: reaper N=2 (cheaper, more cold starts)": {"idle_minutes": 2},
    "alt: reaper N=30 (warmer, more idle)": {"idle_minutes": 30},
    "alt: always gpu-l, pack jobs (team-isolated)": {"node_choice": "largest"},
    "alt: no team isolation (breaks security rule)": {"isolate_teams": False},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    rows, issues = load_trace()
    print(f"Trace: {len(rows)} jobs after cleaning. Issues handled: {issues}\n")

    for name, policy in POLICIES.items():
        runs = [summarise(*replay(rows, seed=s, **policy)) for s in range(1, args.seeds + 1)]
        avg = lambda f: sum(f(r) for r in runs) / len(runs)
        print(f"== {name}  (mean of {args.seeds} provider seeds)")
        print(f"   total cost ${avg(lambda r: r['total_cost']):.2f}, "
              f"idle share {avg(lambda r: r['idle_share']):.1%}, "
              f"wait p50 {avg(lambda r: r['all']['p50']):.1f} / p90 {avg(lambda r: r['all']['p90']):.1f}"
              f" / p99 {avg(lambda r: r['all']['p99']):.1f} min, "
              f"started within 10 min {avg(lambda r: r['all']['within_10_min']):.1%}")
        if name.startswith("ours"):
            print(f"   {'team':10} {'jobs':>5} {'p50':>6} {'p90':>6} {'p99':>7} {'max':>7} {'cost $':>9} {'idle $':>8}")
            first = runs[0]
            for team, t in first["teams"].items():
                print(f"   {team:10} {t['jobs']:>5} {t['p50']:>6} {t['p90']:>6} {t['p99']:>7} "
                      f"{t['max']:>7} {t['cost']:>9.2f} {t['idle_cost']:>8.2f}")
            print(f"   (per-team table is seed 1; nodes launched {first['nodes_launched']}, "
                  f"dead launches {first['dead_launches']})")
        print()


if __name__ == "__main__":
    main()
