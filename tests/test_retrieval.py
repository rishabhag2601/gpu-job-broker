from fastapi.testclient import TestClient

from broker.api import create_app
from broker.retrieval import FailureIndex, evaluate, redact

INDEX = FailureIndex()


def test_precision_on_labelled_queries():
    r = evaluate(INDEX)
    assert r["precision@3"] >= 0.9 and r["precision@5"] >= 0.9
    assert r["unanswerable_correctly_empty"] == "6/6"


def test_secrets_are_redacted_everywhere():
    assert "EXAMPLE-NOT-A-REAL" not in redact("Authorization: Bearer EXAMPLE-NOT-A-REAL-TOKEN")
    for it in INDEX.items:
        assert "not-a-real" not in it["log"].lower()
        assert "not-real" not in it["log"].lower()


def test_pasted_log_and_everyday_words():
    log = "RuntimeError: CUDA error: out of memory while running forward pass at step 12"
    assert INDEX.search(log)[0]["id"] in {"F001", "F002", "F003", "F005"}
    assert INDEX.search("container killed with exit code 137")[0]["resolution"]


def test_empty_and_conflicting_resolutions_are_flagged():
    hits = {h["id"]: h for h in INDEX.search("pod was OOMKilled exit 137", k=10)}
    assert hits["F911"]["resolution"].startswith("(no resolution recorded")
    f900 = INDEX.search("Timed out waiting for response (30000 ms)", k=2)
    assert all(h["conflicting_resolutions"] for h in f900)


def test_search_endpoint(tmp_path):
    c = TestClient(create_app(str(tmp_path / "s.json")))
    r = c.post("/failures/search", json={"query": "loss became nan", "k": 3}).json()
    assert len(r["results"]) == 3
    assert c.post("/failures/search", json={"query": "how do I rename my team"}).json()["results"] == []
