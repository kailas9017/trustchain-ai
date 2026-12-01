"""TrustChain decision engine.

Pipeline for one application:

  1. extract evidence      (evidence.py)  - facts + provenance, conflicts, gaps, stale
  2. resolve fields                       - reliability-weighted value per field
  3. risk model                           - P(default) from resolved values
  4. sensitivity                          - P(default) under each source's version
  5. policy checks                        - hard rules, can be "could not evaluate"
  6. evidence quality + confidence        - penalise conflicts, gaps, staleness
  7. decision                             - approve / reject / human_review
  8. trace                                - every step written to a DecisionTrace
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evidence import EvidenceBundle, extract_evidence
from .reliability import ReliabilityStore
from .schema import (
    Decision,
    DecisionTrace,
    PolicyCheck,
    ReasoningStep,
    Severity,
    SourceType,
    Uncertainty,
)

T_APPROVE = 0.15      # P(default) below this -> approve
T_REJECT = 0.40       # P(default) at/above this -> reject
STALE_WEIGHT = 0.3    # stale evidence counts for less when resolving a field
MIN_QUALITY_FOR_AUTO = 0.70

FEATURES = ["dti", "credit_score", "employment_years", "age", "log_income"]
RESOLVED_FIELDS = ["monthly_income", "existing_emi", "credit_score",
                   "employment_years", "age", "new_emi", "loan_amount", "tenure_months"]


# --------------------------------------------------------------------------
# Field resolution
# --------------------------------------------------------------------------

def _odds(r: float) -> float:
    r = min(max(r, 0.01), 0.99)
    return (r / (1 - r)) ** 2   # squared odds: learned trust bites harder


def resolve(bundle: EvidenceBundle, overrides: Optional[dict[str, SourceType]] = None
            ) -> dict[str, float]:
    """One value per field. Weighted by reliability odds; stale evidence down-weighted.

    `overrides` forces a field to come from one source (used for sensitivity
    analysis and error attribution).
    """
    overrides = overrides or {}
    stale_ids = {s.evidence_id for s in bundle.stale}
    out: dict[str, float] = {}
    for name in RESOLVED_FIELDS:
        items = bundle.by_field(name)
        if not items:
            continue
        if name in overrides:
            forced = [e for e in items if e.source == overrides[name]]
            if forced:
                out[name] = float(forced[0].value)
                continue
        w = np.array([_odds(e.source_reliability) * (STALE_WEIGHT if e.evidence_id in stale_ids else 1.0)
                      for e in items])
        v = np.array([float(e.value) for e in items])
        out[name] = float((w * v).sum() / w.sum())
    return out


def features_from(values: dict[str, float]) -> np.ndarray:
    income = max(values.get("monthly_income", 1.0), 1.0)
    dti = (values.get("existing_emi", 0.0) + values.get("new_emi", 0.0)) / income
    return np.array([[dti, values.get("credit_score", 650.0), values.get("employment_years", 0.0),
                      values.get("age", 30.0), math.log(income)]])


# --------------------------------------------------------------------------
# Risk model
# --------------------------------------------------------------------------

class RiskModel:
    """Logistic regression: well calibrated and each feature's push is explainable."""

    def __init__(self) -> None:
        self.pipe = Pipeline([("scale", StandardScaler()),
                              ("lr", LogisticRegression(max_iter=1000))])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RiskModel":
        self.pipe.fit(X, y)
        return self

    def p_default(self, x: np.ndarray) -> float:
        return float(self.pipe.predict_proba(x)[0, 1])

    def contributions(self, x: np.ndarray) -> dict[str, float]:
        """Per-feature contribution to the log-odds (relative to the average applicant)."""
        z = self.pipe.named_steps["scale"].transform(x)[0]
        coef = self.pipe.named_steps["lr"].coef_[0]
        return {f: round(float(c * v), 3) for f, c, v in zip(FEATURES, coef, z)}


def train_risk_model(applications: list[dict], outcomes: dict[str, int]) -> RiskModel:
    """Train on historical applications whose sources fully agreed (verified records)."""
    X, y = [], []
    for app in applications:
        b = extract_evidence(app)
        if b.conflicts or b.missing or b.stale:
            continue
        X.append(features_from(resolve(b))[0])
        y.append(outcomes[app["application_id"]])
    return RiskModel().fit(np.array(X), np.array(y))


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------

def policy_checks(values: dict[str, float], bundle: EvidenceBundle) -> list[PolicyCheck]:
    income = values.get("monthly_income")
    dti = ((values.get("existing_emi", 0) + values.get("new_emi", 0)) / income) if income else None
    has_bank_income = bundle.get("monthly_income", SourceType.BANK_STATEMENT) is not None
    bureau_stale = any(":credit_bureau:" in s.evidence_id for s in bundle.stale)
    loan = values.get("loan_amount", 0)
    score = values.get("credit_score")

    return [
        PolicyCheck(rule_id="P1", description="Credit score must be at least 600",
                    passed=None if score is None else score >= 600,
                    detail=f"score={score:.0f}" if score is not None else "no bureau score"),
        PolicyCheck(rule_id="P2", description="Debt-to-income must not exceed 55%",
                    passed=None if dti is None else dti <= 0.55,
                    detail=f"DTI={dti:.0%}" if dti is not None else "income unknown"),
        PolicyCheck(rule_id="P3", description="Loans above ₹10 lakh need bank-verified income",
                    passed=True if loan <= 1_000_000 else (True if has_bank_income else None),
                    detail=(f"loan=₹{loan:,.0f}; bank statement "
                            f"{'present' if has_bank_income else 'missing'}")),
        PolicyCheck(rule_id="P4", description="At least 1 year of employment",
                    passed=values.get("employment_years", 0) >= 1,
                    detail=f"employment={values.get('employment_years', 0):.1f} yrs"),
        PolicyCheck(rule_id="P5", description="Credit report must be under 180 days old",
                    passed=not bureau_stale,
                    detail="stale report" if bureau_stale else "fresh report"),
    ]


HARD_RULES = {"P1", "P2", "P4"}     # failing these -> reject
REVIEW_RULES = {"P3", "P5"}         # failing or unknown -> human review


# --------------------------------------------------------------------------
# Confidence
# --------------------------------------------------------------------------

SEVERITY_PENALTY = {Severity.LOW: 0.1, Severity.MEDIUM: 0.2, Severity.HIGH: 0.35}


def evidence_quality(bundle: EvidenceBundle) -> tuple[float, list[str]]:
    """0..1. Conflicts cost less once we have learned which source to trust."""
    q, notes = 1.0, []
    by_id = {e.evidence_id: e for e in bundle.evidence}
    for c in bundle.conflicts:
        a, b = (by_id[i] for i in c.evidence_ids)
        ra, rb = a.source_reliability, b.source_reliability
        ambiguity = 1 - abs(ra - rb) / (ra + rb)          # 1 = no idea who is right
        pen = SEVERITY_PENALTY[c.severity] * ambiguity
        q *= 1 - pen
        notes.append(f"{c.field} conflict ({c.relative_gap:.0%} gap); "
                     f"trust {a.source.value}={ra:.2f} vs {b.source.value}={rb:.2f} "
                     f"-> -{pen:.0%}")
    if any(m.field == "monthly_income" for m in bundle.missing):
        q *= 0.75
        notes.append("income not verified by bank statement -> -25%")
    if bundle.stale:
        q *= 0.85
        notes.append("stale credit report -> -15%")
    return round(q, 4), notes


def risk_signals(bundle: EvidenceBundle) -> list[str]:
    """Warning signs that may carry risk of their own, beyond the values involved."""
    sig = []
    by_id = {e.evidence_id: e for e in bundle.evidence}
    for c in bundle.conflicts:
        a, b = (by_id[i] for i in c.evidence_ids)
        hi = a if float(a.value) > float(b.value) else b
        sig.append(f"conflict:{c.field}:{hi.source.value}_higher")
    if any(m.expected_source == SourceType.BANK_STATEMENT for m in bundle.missing):
        sig.append("missing:bank_statement")
    if any(":credit_bureau:" in s.evidence_id for s in bundle.stale):
        sig.append("stale:credit_bureau")
    return sorted(set(sig))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def model_confidence(p: float) -> float:
    """How clearly p sits inside a decision band (0.5 at a threshold, 1.0 far from it)."""
    d = min(abs(p - T_APPROVE), abs(p - T_REJECT))
    return min(1.0, 0.5 + d / 0.2)


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------

@dataclass
class TrustChainEngine:
    model: RiskModel
    reliability: ReliabilityStore

    def _rel(self, source: SourceType, field_name: str) -> float:
        return self.reliability.reliability(source, field_name)

    def decide(self, application: dict[str, Any]) -> DecisionTrace:
        bundle = extract_evidence(application, reliability=self._rel)
        trace = DecisionTrace(
            trace_id=f"TR-{uuid.uuid4().hex[:10]}",
            application_id=bundle.application_id,
            evidence=bundle.evidence, conflicts=bundle.conflicts,
            missing=bundle.missing, stale=bundle.stale,
        )
        steps: list[ReasoningStep] = []

        def say(text: str, ids: Optional[list[str]] = None) -> None:
            steps.append(ReasoningStep(step=len(steps) + 1, statement=text, evidence_ids=ids or []))

        say(f"Collected {len(bundle.evidence)} facts from "
            f"{len({e.source for e in bundle.evidence})} sources.")
        for c in bundle.conflicts:
            say(f"Conflict on {c.field}: {c.note} ({c.severity.value}).", c.evidence_ids)
        for m in bundle.missing:
            if m.field == "monthly_income":
                say(f"Missing: {m.reason}; income rests on the applicant's word only.")
        for s in bundle.stale:
            if s.evidence_id.endswith("credit_score"):
                say(f"Credit report is {s.age_days} days old (limit {s.max_age_days}); "
                    f"down-weighted.", [s.evidence_id])

        values = resolve(bundle)
        x = features_from(values)
        p_model = self.model.p_default(x)
        contrib = self.model.contributions(x)
        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:3]
        say(f"Resolved income ₹{values.get('monthly_income', 0):,.0f}, DTI "
            f"{x[0, 0]:.0%}, score {values.get('credit_score', 0):.0f}. "
            f"Model P(default) = {p_model:.1%}. Biggest drivers: "
            + ", ".join(f"{k} ({'+' if v > 0 else ''}{v:.2f})" for k, v in top) + ".")

        # Warning signs can carry risk of their own (someone who overstates income is
        # riskier than their numbers say). The feedback loop learns how much.
        signals = risk_signals(bundle)
        adj = sum(self.reliability.bias(s) for s in signals)
        p = _sigmoid(_logit(p_model) + adj)
        if signals and abs(adj) >= 0.01:
            say(f"Learned risk from warning signs ({', '.join(signals)}): "
                f"{'+' if adj > 0 else ''}{adj:.2f} log-odds -> adjusted P(default) {p:.1%}.")

        # Sensitivity: what if we believed each conflicting source alone?
        alt_ps: dict[str, float] = {}
        by_id = {e.evidence_id: e for e in bundle.evidence}
        for c in bundle.conflicts:
            for eid in c.evidence_ids:
                src = by_id[eid].source
                alt_ps[f"{c.field}<-{src.value}"] = round(_sigmoid(_logit(
                    self.model.p_default(features_from(resolve(bundle, {c.field: src})))) + adj), 4)
        if alt_ps:
            say("If we trusted each source alone: "
                + ", ".join(f"{k}: {v:.1%}" for k, v in alt_ps.items()) + ".")

        checks = policy_checks(values, bundle)
        trace.policy_checks = checks
        hard_fail = [c for c in checks if c.rule_id in HARD_RULES and c.passed is False]
        review = [c for c in checks if c.rule_id in REVIEW_RULES and c.passed is not True]

        q, q_notes = evidence_quality(bundle)
        mc = model_confidence(p)
        crosses = bool(alt_ps) and (
            (min(alt_ps.values()) < T_APPROVE <= max(alt_ps.values()))
            or (min(alt_ps.values()) < T_REJECT <= max(alt_ps.values())))

        if hard_fail:
            decision = Decision.REJECT
            say("Rejected by policy: " + "; ".join(f"{c.rule_id} {c.description} ({c.detail})"
                                                   for c in hard_fail) + ".")
        elif review:
            decision = Decision.HUMAN_REVIEW
            say("Needs human review: " + "; ".join(f"{c.rule_id} {c.description} ({c.detail})"
                                                   for c in review) + ".")
        elif crosses and q < MIN_QUALITY_FOR_AUTO:
            decision = Decision.HUMAN_REVIEW
            say(f"Decision flips depending on which source is believed and evidence quality "
                f"is {q:.0%} (< {MIN_QUALITY_FOR_AUTO:.0%}); sending to a human.")
        elif p < T_APPROVE:
            decision = Decision.APPROVE
            say(f"P(default) {p:.1%} is below the {T_APPROVE:.0%} approval line.")
        elif p >= T_REJECT:
            decision = Decision.REJECT
            say(f"P(default) {p:.1%} is above the {T_REJECT:.0%} rejection line.")
        else:
            decision = Decision.HUMAN_REVIEW
            say(f"P(default) {p:.1%} is in the grey zone ({T_APPROVE:.0%}-{T_REJECT:.0%}).")

        trace.decision = decision
        trace.reasoning = steps
        trace.uncertainty = Uncertainty(
            model_probability=round(p_model, 4),
            risk_signals=signals,
            signal_adjustment=round(adj, 4),
            adjusted_probability=round(p, 4),
            evidence_quality=q,
            final_confidence=round(q * mc, 4),
            notes=q_notes + ([f"sensitivity: {alt_ps}"] if alt_ps else []),
        )
        # Keep the inputs needed later for error attribution.
        trace.uncertainty.notes.append(f"resolved={ {k: round(v, 2) for k, v in values.items()} }")
        return trace
