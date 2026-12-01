import json
from pathlib import Path

import pandas as pd
import pytest

from trustchain.data.simulate import simulate
from trustchain.engine import TrustChainEngine, train_risk_model
from trustchain.evidence import extract_evidence
from trustchain.feedback import apply_outcome
from trustchain.reliability import ReliabilityStore
from trustchain.schema import Decision, DecisionTrace, SourceType
from trustchain.simulate_stream import run


@pytest.fixture(scope="module")
def sim():
    apps, outcomes, gt = simulate(1200, seed=7)
    return apps, dict(zip(outcomes.application_id, outcomes.defaulted)), gt.set_index("application_id")


@pytest.fixture(scope="module")
def model(sim):
    apps, y, _ = sim
    return train_risk_model(apps[:600], y)


def test_conflict_detection_matches_ground_truth(sim):
    apps, _, gt = sim
    hits = []
    for a in apps:
        b = extract_evidence(a)
        g = gt.loc[a["application_id"]]
        if g.bank_missing:
            assert any(m.expected_source == SourceType.BANK_STATEMENT for m in b.missing)
            continue
        hits.append((bool(g.income_inflated), any(c.field == "monthly_income" for c in b.conflicts)))
        assert bool(g.bureau_stale) == bool(b.stale)
    h = pd.DataFrame(hits, columns=["truth", "flag"])
    assert h[h.truth].flag.mean() > 0.95           # recall
    assert h[~h.truth].flag.mean() < 0.05          # false positive rate


def test_trace_is_complete_and_serialisable(sim, model):
    apps, _, _ = sim
    eng = TrustChainEngine(model=model, reliability=ReliabilityStore())
    t = eng.decide(apps[650])
    assert t.decision in Decision
    assert t.evidence and t.reasoning and t.policy_checks
    assert 0 <= t.uncertainty.final_confidence <= 1
    again = DecisionTrace.model_validate_json(t.model_dump_json())
    assert again.trace_id == t.trace_id


def test_feedback_learns_form_income_is_less_reliable(sim, model):
    apps, y, gt = sim
    eng = TrustChainEngine(model=model, reliability=ReliabilityStore())
    for a in apps[600:]:
        t = eng.decide(a)
        apply_outcome(eng, a, t, bool(y[a["application_id"]]))
    rel = eng.reliability
    assert rel.reliability("bank_statement", "monthly_income") > rel.reliability("applicant_form", "monthly_income")
    assert rel.reliability("bank_statement", "existing_emi") > rel.reliability("credit_bureau", "existing_emi")


def test_stream_learning_beats_static_on_conflicted(tmp_path: Path):
    apps, outcomes, gt = simulate(2000, seed=42)
    with open(tmp_path / "applications.jsonl", "w") as f:
        for a in apps:
            f.write(json.dumps(a) + "\n")
    outcomes.to_csv(tmp_path / "outcomes.csv", index=False)
    r = run(tmp_path, tmp_path)
    s, l = r["conflicted"]["static"], r["conflicted"]["learning"]
    assert l["brier"] < s["brier"]
    assert l["ece"] < s["ece"]
    assert l["human_review_rate"] < s["human_review_rate"]
