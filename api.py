"""TrustChain AI - REST API.

Run:  uvicorn api:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from trustchain import service
from trustchain.feedback import apply_outcome
from trustchain.schema import DecisionTrace

app = FastAPI(title="TrustChain AI", version="0.1.0",
              description="Self-auditing decision engine with evidence provenance, "
                          "conflict detection, confidence and an outcome feedback loop.")

# One engine for the API's lifetime; it keeps learning from /outcome calls.
ENGINE = None


def engine():
    global ENGINE
    if ENGINE is None:
        ENGINE = service.engine(learned=True)
    return ENGINE


class OutcomeIn(BaseModel):
    trace_id: str
    defaulted: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/decide", response_model=DecisionTrace)
def decide(application: dict[str, Any]) -> DecisionTrace:
    """Decide on an application (same shape as a line of data/applications.jsonl)."""
    if "application_id" not in application or "sources" not in application:
        raise HTTPException(422, "application must have application_id and sources")
    trace = engine().decide(application)
    service.store().save(trace)
    return trace


@app.post("/decide/{application_id}", response_model=DecisionTrace)
def decide_existing(application_id: str) -> DecisionTrace:
    app_ = service.applications().get(application_id)
    if app_ is None:
        raise HTTPException(404, "unknown application_id")
    return decide(app_)


@app.get("/traces/{trace_id}", response_model=DecisionTrace)
def get_trace(trace_id: str) -> DecisionTrace:
    t = service.store().get(trace_id)
    if t is None:
        raise HTTPException(404, "unknown trace_id")
    return t


@app.post("/outcome", response_model=DecisionTrace)
def outcome(body: OutcomeIn) -> DecisionTrace:
    """Report what really happened. Updates source trust and attributes errors."""
    st = service.store()
    t = st.get(body.trace_id)
    if t is None:
        raise HTTPException(404, "unknown trace_id")
    app_ = service.applications().get(t.application_id)
    if app_ is None:
        raise HTTPException(409, "application for this trace is not on file")
    res = apply_outcome(engine(), app_, t, body.defaulted)
    st.save(res.trace)
    return res.trace


@app.get("/reliability")
def reliability() -> dict:
    return engine().reliability.as_dict()


@app.get("/report")
def report() -> dict:
    r = service.report()
    return {k: r[k] for k in ("config", "overall", "conflicted", "per_batch")}
