from broker.broker import Broker
from broker.cost import cost_report
from broker.store import load, save
from tests.test_broker import quiet_provider


def test_cost_busy_and_idle_split():
    b = Broker(provider=quiet_provider(), idle_minutes=10)
    j = b.submit("nlp", 2, 60)            # gpu-m: 4 GPUs at 4.50/h
    b.advance(5)                          # ready at 5
    b.advance(65)
    b.complete(j.id)                      # ran 60 min on half the node
    b.advance(200)                        # reaped at 75
    r = cost_report(b, 0, 200)
    nlp = r["teams"]["nlp"]
    assert nlp["gpu_hours"] == 2.0
    assert nlp["busy_cost"] == 2.25       # 4.50 * 1h * 2/4
    node_total = 4.50 * 75 / 60           # launched 0, terminated 75
    assert abs(nlp["total_cost"] - node_total) < 1e-6
    assert abs(nlp["idle_cost"] - (node_total - 2.25)) < 1e-6


def test_ten_minute_minimum():
    b = Broker(provider=quiet_provider(), idle_minutes=1)
    j = b.submit("nlp", 1, 1)             # gpu-s 1.00/h
    b.advance(5)
    b.cancel(j.id)                        # node reaped at 6 -> billed 10 min
    b.advance(30)
    assert abs(cost_report(b)["total_cost"] - round(10 / 60, 2)) < 1e-9


def test_window_clips_cost():
    b = Broker(provider=quiet_provider(), idle_minutes=10)
    b.submit("nlp", 1, 60, actual_minutes=60)
    b.advance(200)                        # node alive 0..75
    first = cost_report(b, 0, 30)["total_cost"]
    assert abs(first - 0.5) < 1e-9


def test_restart_keeps_jobs_nodes_cost_and_clock(tmp_path):
    path = str(tmp_path / "state.json")
    b = Broker()                          # default provider: random outages / dead nodes
    jobs = [b.submit(t, g, 30, key=f"k{i}", actual_minutes=20)
            for i, (t, g) in enumerate([("nlp", 1), ("vision", 4), ("nlp", 8)])]
    b.advance(12)
    save(b, path)

    b2 = load(path)
    assert b2.now == 12
    assert {j.id: j.state for j in b2.jobs.values()} == {j.id: j.state for j in b.jobs.values()}
    assert cost_report(b2) == cost_report(b)

    # both copies continue identically (same random state, same events)
    b.advance(500)
    b2.advance(500)
    assert cost_report(b2) == cost_report(b)
    assert [n.state for n in b2.nodes.values()] == [n.state for n in b.nodes.values()]
    assert b2.submit("nlp", 1, 30, key="k0").id == jobs[0].id   # keys survive


def test_load_without_file_starts_fresh(tmp_path):
    b = load(str(tmp_path / "missing.json"), idle_minutes=3)
    assert b.now == 0 and b.idle_minutes == 3
