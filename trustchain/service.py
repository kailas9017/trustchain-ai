"""Shared setup used by the API and the UI.

On first start it generates the simulated data and runs the stream once, so a
fresh clone (or a Hugging Face Space) works with no manual steps.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .data.simulate import simulate
from .engine import RiskModel, TrustChainEngine, train_risk_model
from .reliability import ReliabilityStore
from .simulate_stream import N_HISTORY, run
from .store import TraceStore

DATA = Path(__file__).resolve().parent.parent / "data"


def ensure_data() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    if not (DATA / "applications.jsonl").exists():
        apps, outcomes, gt = simulate(2000, 42)
        with open(DATA / "applications.jsonl", "w") as f:
            for a in apps:
                f.write(json.dumps(a) + "\n")
        outcomes.to_csv(DATA / "outcomes.csv", index=False)
        gt.to_csv(DATA / "ground_truth.csv", index=False)
    if not (DATA / "report.json").exists() or not (DATA / "reliability.json").exists():
        run(DATA, DATA)


@lru_cache(maxsize=1)
def applications() -> dict[str, dict]:
    ensure_data()
    return {a["application_id"]: a for a in map(json.loads, open(DATA / "applications.jsonl"))}


@lru_cache(maxsize=1)
def outcomes() -> dict[str, int]:
    ensure_data()
    o = pd.read_csv(DATA / "outcomes.csv")
    return dict(zip(o.application_id, o.defaulted))


@lru_cache(maxsize=1)
def ground_truth() -> pd.DataFrame:
    ensure_data()
    return pd.read_csv(DATA / "ground_truth.csv").set_index("application_id")


@lru_cache(maxsize=1)
def model() -> RiskModel:
    apps = list(applications().values())[:N_HISTORY]
    return train_risk_model(apps, outcomes())


def engine(learned: bool = True) -> TrustChainEngine:
    rel = ReliabilityStore.load(DATA / "reliability.json") if learned else ReliabilityStore()
    return TrustChainEngine(model=model(), reliability=rel)


@lru_cache(maxsize=1)
def report() -> dict:
    ensure_data()
    return json.loads((DATA / "report.json").read_text())


def store() -> TraceStore:
    ensure_data()
    return TraceStore(DATA / "traces.db")


def demo_cases() -> dict[str, str]:
    """Hand-picked stream applications that show each behaviour."""
    gt = ground_truth()
    stream_ids = list(applications())[N_HISTORY:]
    g = gt.loc[stream_ids]
    clean = g[(g.income_inflated == 0) & (g.bank_missing == 0) & (g.bureau_stale == 0)]
    y = pd.Series(outcomes())
    inflated = g[(g.income_inflated == 1) & (g.bank_missing == 0) & (g.bureau_stale == 0)].index
    # Prefer an inflated-income case where learning changes the decision and the
    # applicant really did default: that is the story the demo needs to tell.
    e_static, e_learned = engine(False), engine(True)
    inflated_pick = inflated[0]
    for app_id in inflated:
        if y[app_id] != 1:
            continue
        a = applications()[app_id]
        if e_static.decide(a).decision.value == "approve" and \
                e_learned.decide(a).decision.value != "approve":
            inflated_pick = app_id
            break
    picks = {
        "Clean application (all sources agree)": clean[clean.p_default < 0.08].index[0],
        "Inflated income on the form": inflated_pick,
        "Stale credit bureau report": g[(g.bureau_stale == 1) & (g.bank_missing == 0)
                                        & (g.income_inflated == 0)].index[0],
        "Bank statement missing": g[(g.bank_missing == 1) & (g.income_inflated == 0)].index[0],
        "Everything wrong at once": g[(g.income_inflated == 1) & (g.bureau_stale == 1)
                                      & (g.bank_missing == 0)].index[0],
    }
    return {k: str(v) for k, v in picks.items()}


def reliability_snapshot() -> dict:
    ensure_data()
    return json.loads((DATA / "reliability.json").read_text())


@lru_cache(maxsize=2)
def robustness(german: bool) -> dict | None:
    """Multi-seed results. Built at deploy time; computed on first request if missing."""
    path = DATA / ("robustness_german.json" if german else "robustness.json")
    if not path.exists():
        from .evaluate import evaluate
        res = evaluate(list(range(101, 106)), german=german)
        path.write_text(json.dumps(res, indent=2))
    return json.loads(path.read_text())
