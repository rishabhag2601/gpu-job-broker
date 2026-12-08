from broker.replay import load_trace, percentile, replay


def test_trace_cleaning():
    rows, issues = load_trace()
    assert issues["duplicate_dropped"] == 14
    assert issues["rejected_16_gpus"] == 1
    assert all(r["gpus"] in (1, 2, 4, 8) for r in rows)
    assert all(a["t"] <= b["t"] for a, b in zip(rows, rows[1:]))


def test_percentile_nearest_rank():
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([5], 90) == 5


def test_replay_finishes_every_job():
    rows, _ = load_trace()
    broker, waits = replay(rows[:60], seed=1)
    assert all(j.state in ("succeeded", "failed", "cancelled") for j in broker.jobs.values())
    assert all(w >= 0 for ws in waits.values() for w in ws)
