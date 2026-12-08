import pytest

from broker.broker import Broker, BrokerError
from broker.provider import CapacityUnavailable, FakeProvider


def quiet_provider(**kw):
    """Deterministic provider: no outages, no dead nodes, 5-minute boot."""
    args = dict(outage_start_prob=0, dead_prob=0, boot_minutes=(5, 5))
    args.update(kw)
    return FakeProvider(**args)


def make(**kw):
    return Broker(provider=quiet_provider(), **kw)


# --- 1. submit + idempotency -------------------------------------------------
def test_same_key_returns_same_job():
    b = make()
    a = b.submit("nlp", 1, 30, key="abc")
    again = b.submit("nlp", 1, 30, key="abc")
    assert a.id == again.id
    assert len(b.jobs) == 1


def test_invalid_input_rejected():
    b = make()
    for bad in [dict(gpus=3), dict(gpus=16), dict(priority="urgent"), dict(est_minutes=0)]:
        args = dict(team="nlp", gpus=1, est_minutes=10, priority="normal")
        args.update(bad)
        with pytest.raises(BrokerError):
            b.submit(**args)


# --- 2. scheduling -------------------------------------------------------------
def test_job_launches_smallest_fitting_node_and_starts_when_ready():
    b = make()
    job = b.submit("nlp", 2, 30)
    node = b.nodes[job.node_id]
    assert node.type == "gpu-m" and job.state == "queued"
    b.advance(5)
    assert job.state == "running" and job.started_at == 5


def test_jobs_share_a_node_of_the_same_team_only():
    b = make()
    j1 = b.submit("nlp", 2, 30)
    j2 = b.submit("nlp", 2, 30)       # fits in the same gpu-m
    j3 = b.submit("vision", 1, 30)    # other team -> own node
    assert j1.node_id == j2.node_id
    assert j3.node_id != j1.node_id
    assert len(b.nodes) == 2


def test_provider_outage_backs_off_then_recovers():
    b = make()
    b.provider.outage_until = 20      # provider says no until t=20
    job = b.submit("nlp", 1, 30)
    assert job.node_id is None and b.launch_blocked_until == 1
    b.advance(19)
    assert job.node_id is None        # still retrying with backoff 1,2,4,8,16
    b.advance(60)
    assert job.state == "running"


def test_dead_node_puts_job_back_in_queue():
    b = Broker(provider=quiet_provider(dead_prob=1.0))
    job = b.submit("nlp", 1, 30)
    first = job.node_id
    b.provider.dead_prob = 0          # the next launch works
    b.advance(15)                     # first node reported failed at t=15
    assert b.nodes[first].state == "dead"
    assert job.node_id != first
    b.advance(25)
    assert job.state == "running"


def test_node_limit_is_respected():
    b = make()
    jobs = [b.submit(f"team{i}", 1, 30) for i in range(12)]
    assert len(b.alive_nodes()) == 10
    assert sum(1 for j in jobs if j.node_id is None) == 2


def test_provider_itself_refuses_more_than_ten_nodes():
    p = quiet_provider()
    for _ in range(10):
        p.launch_node("gpu-s", 0)
    with pytest.raises(CapacityUnavailable):
        p.launch_node("gpu-s", 0)


# --- 3. idle reaper --------------------------------------------------------------
def test_idle_node_is_reaped_after_n_minutes():
    b = make(idle_minutes=10)
    job = b.submit("nlp", 1, 30)
    b.advance(5)
    b.complete(job.id)
    node = b.nodes[job.node_id]
    b.advance(14)
    assert node.state == "ready"
    b.advance(15)
    assert node.state == "terminated" and node.ended_at == 15


def test_new_work_cancels_the_reap():
    b = make(idle_minutes=10)
    j1 = b.submit("nlp", 1, 30)
    b.advance(5)
    b.complete(j1.id)
    b.advance(10)
    j2 = b.submit("nlp", 1, 30)       # reuses the idle node
    assert j2.node_id == j1.node_id and j2.state == "running"
    b.advance(30)
    assert b.nodes[j1.node_id].state == "ready"


# --- 4. lifecycle ------------------------------------------------------------------
def test_cancel_queued_and_running():
    b = make()
    queued = b.submit("nlp", 1, 30)
    b.cancel(queued.id)
    assert queued.state == "cancelled"
    running = b.submit("nlp", 1, 30)
    b.advance(10)
    assert running.state == "running"
    b.cancel(running.id)
    assert running.state == "cancelled" and b.nodes[running.node_id].used_gpus == 0


def test_cancel_finished_job_is_noop():
    b = make()
    j = b.submit("nlp", 1, 30)
    b.advance(5)
    b.complete(j.id, ok=False)
    b.cancel(j.id)
    assert j.state == "failed"


def test_simulated_end_from_actual_minutes():
    b = make()
    j = b.submit("nlp", 1, 30, actual_minutes=40, outcome="failed")
    b.advance(100)
    assert j.state == "failed" and j.ended_at == 45


# --- 5. fairness -------------------------------------------------------------------
def test_high_priority_first_then_team_with_fewer_gpus():
    b = make()
    # fill all 10 node slots with vision so everything else has to queue
    busy = [b.submit("vision", 1, 30) for _ in range(10)]
    b.advance(5)
    more_vision = b.submit("vision", 1, 30)
    nlp = b.submit("nlp", 1, 30)
    high = b.submit("speech", 1, 30, priority="high")
    order = [j.id for j in b.queue()]
    assert order == [high.id, nlp.id, more_vision.id]
