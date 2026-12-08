"""HTTP API. Run:  uvicorn broker.api:app --reload   (docs at /docs)

State lives in STATE_PATH (default state.json) and is saved after every
request that changes something, so stopping and starting the server loses nothing.
The clock is simulated: POST /clock/advance moves it forward.
"""
import os
import threading
from dataclasses import asdict
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .broker import BrokerError
from .cost import cost_report
from .retrieval import FailureIndex
from .store import load, save


class SubmitRequest(BaseModel):
    team: str = Field(min_length=1)
    gpus: Literal[1, 2, 4, 8]
    est_minutes: float = Field(gt=0)
    priority: Literal["low", "normal", "high"] = "normal"
    idempotency_key: Optional[str] = None


class CompleteRequest(BaseModel):
    ok: bool = True


class AdvanceRequest(BaseModel):
    minutes: float = Field(ge=0)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)


def create_app(state_path=None):
    state_path = state_path or os.environ.get("STATE_PATH", "state.json")
    app = FastAPI(title="Northwind GPU Job Broker")
    app.state.broker = load(state_path)
    lock = threading.Lock()        # one request changes the broker at a time
    index = FailureIndex()         # built once at startup (59 logs, milliseconds)

    def changed():
        save(app.state.broker, state_path)

    def job_or_404(job_id):
        try:
            return app.state.broker._job(job_id)
        except KeyError:
            raise HTTPException(404, f"job {job_id} not found")

    @app.post("/jobs", status_code=201)
    def submit(req: SubmitRequest):
        with lock:
            try:
                job = app.state.broker.submit(req.team, req.gpus, req.est_minutes,
                                              req.priority, key=req.idempotency_key)
            except BrokerError as e:
                raise HTTPException(400, str(e))
            changed()
            return asdict(job)

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        with lock:
            return asdict(job_or_404(job_id))

    @app.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        with lock:
            job_or_404(job_id)
            job = app.state.broker.cancel(job_id)
            changed()
            return asdict(job)

    @app.post("/jobs/{job_id}/complete")
    def complete(job_id: str, req: CompleteRequest = CompleteRequest()):
        with lock:
            job_or_404(job_id)
            try:
                job = app.state.broker.complete(job_id, req.ok)
            except BrokerError as e:
                raise HTTPException(409, str(e))
            changed()
            return asdict(job)

    @app.get("/queue")
    def queue():
        with lock:
            return [asdict(j) for j in app.state.broker.queue()]

    @app.get("/nodes")
    def nodes(include_ended: bool = False):
        with lock:
            b = app.state.broker
            ns = b.nodes.values() if include_ended else b.alive_nodes()
            return [asdict(n) | {"free_gpus": n.free_gpus} for n in ns]

    @app.get("/cost")
    def cost(start: float = 0.0, end: Optional[float] = None):
        with lock:
            return cost_report(app.state.broker, start, end)

    @app.get("/clock")
    def clock():
        return {"now": app.state.broker.now}

    @app.post("/clock/advance")
    def advance(req: AdvanceRequest):
        with lock:
            b = app.state.broker
            b.advance(b.now + req.minutes)
            changed()
            return {"now": b.now}

    @app.post("/failures/search")
    def search_failures(req: SearchRequest):
        """Paste a failed job's log or ask a question; get similar past failures."""
        results = index.search(req.query, k=req.k)
        return {"results": results,
                "note": None if results else "No similar past failure found."}

    return app


app = create_app()
