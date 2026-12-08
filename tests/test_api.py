from fastapi.testclient import TestClient

from broker.api import create_app


def client(path):
    return TestClient(create_app(str(path)))


def test_submit_idempotent_cancel_and_restart(tmp_path):
    path = tmp_path / "state.json"
    c = client(path)
    body = {"team": "nlp", "gpus": 1, "est_minutes": 30, "idempotency_key": "abc"}
    r1 = c.post("/jobs", json=body)
    r2 = c.post("/jobs", json=body)
    assert r1.status_code == 201 and r1.json()["id"] == r2.json()["id"]

    assert c.post("/jobs", json=body | {"gpus": 3, "idempotency_key": "x"}).status_code == 422
    job_id = r1.json()["id"]
    c.post("/clock/advance", json={"minutes": 30})
    assert c.get(f"/jobs/{job_id}").json()["state"] == "running"
    assert len(c.get("/nodes").json()) == 1

    # "restart": a new app on the same state file
    c2 = client(path)
    assert c2.get("/clock").json()["now"] == 30
    assert c2.get(f"/jobs/{job_id}").json()["state"] == "running"
    assert c2.post(f"/jobs/{job_id}/cancel").json()["state"] == "cancelled"
    assert c2.get("/cost").json()["total_cost"] > 0
    assert c2.get("/jobs/j-999").status_code == 404
