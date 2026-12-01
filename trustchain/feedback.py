"""Outcome feedback loop and error attribution.

When the real outcome of a decision arrives:

1. Record it on the trace and mark whether the decision was right.
2. For every conflict in that trace, re-run the model using each source's
   value alone and score each version against the real outcome (log-loss).
   The source whose version predicted the outcome better "wins".
3. Update that source's Beta reliability by how much better it did.
   Log-loss is a proper scoring rule, so over many outcomes the source that
   tells the truth wins on balance, even though any single outcome is noisy.
4. Error attribution: if the decision was wrong, name the evidence/sources
   that pushed it the wrong way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .engine import (T_APPROVE, T_REJECT, TrustChainEngine, _logit, _sigmoid, features_from,
                     resolve)
from .evidence import extract_evidence
from .schema import Decision, DecisionTrace, Outcome

LEARNING_RATE = 4.0   # scales loss differences into Beta pseudo-counts


def _logloss(p: float, y: int) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def decision_correct(decision: Decision, defaulted: bool) -> bool | None:
    if decision == Decision.APPROVE:
        return not defaulted
    if decision == Decision.REJECT:
        return defaulted
    return None   # human review: judged by the human, not scored here


@dataclass
class FeedbackResult:
    trace: DecisionTrace
    updates: list[dict]


def apply_outcome(engine: TrustChainEngine, application: dict, trace: DecisionTrace,
                  defaulted: bool, step: int | None = None) -> FeedbackResult:
    y = int(defaulted)
    # Re-extract with the reliabilities that were used at decision time.
    rel_at_decision = {(e.source, e.field): e.source_reliability for e in trace.evidence}
    bundle = extract_evidence(application, reliability=lambda s, f: rel_at_decision.get((s, f), 0.5))
    by_id = {e.evidence_id: e for e in bundle.evidence}

    def p_with(field_name, source) -> float:
        # Raw model probability: "whose VALUE was right?" is a separate question from
        # "does the warning sign itself carry risk?", which update_bias learns below.
        return engine.model.p_default(features_from(resolve(bundle, {field_name: source})))

    updates: list[dict] = []
    for c in bundle.conflicts:
        a, b = (by_id[i] for i in c.evidence_ids)
        pa, pb = p_with(c.field, a.source), p_with(c.field, b.source)
        la, lb = _logloss(pa, y), _logloss(pb, y)
        if abs(la - lb) < 1e-4:
            continue
        winner, loser = (a, b) if la < lb else (b, a)
        w = LEARNING_RATE * abs(la - lb)
        engine.reliability.update(winner.source, loser.source, c.field, weight=w)
        updates.append({"field": c.field, "winner": winner.source.value, "loser": loser.source.value,
                        "p_winner": round(min(pa, pb) if la < lb else max(pa, pb), 4),
                        "loss_gap": round(abs(la - lb), 4), "weight": round(w, 4)})
    # Learn how much risk the warning signs themselves carry.
    u = trace.uncertainty
    if u.risk_signals and u.adjusted_probability is not None:
        engine.reliability.update_bias(u.risk_signals, y - u.adjusted_probability)
    if step is not None:
        engine.reliability.snapshot(step)

    correct = decision_correct(trace.decision, defaulted) if trace.decision else None
    attributed: list[str] = []
    if correct is False:
        attributed = attribute_error(engine, bundle, trace, defaulted)

    trace.outcome = Outcome(defaulted=defaulted, decision_was_correct=correct,
                            attributed_sources=attributed)
    return FeedbackResult(trace=trace, updates=updates)


def attribute_error(engine: TrustChainEngine, bundle, trace: DecisionTrace,
                    defaulted: bool) -> list[str]:
    """Which evidence pushed a wrong decision?

    For each conflicting field, swap in the other source's value; if that
    would have produced the right decision, blame the source we leaned on.
    Otherwise fall back to the model's biggest drivers.
    """
    blamed: list[str] = []
    by_id = {e.evidence_id: e for e in bundle.evidence}
    for c in bundle.conflicts:
        for eid in c.evidence_ids:
            alt = by_id[eid]
            p_alt = _sigmoid(_logit(engine.model.p_default(
                features_from(resolve(bundle, {c.field: alt.source})))) + trace.uncertainty.signal_adjustment)
            alt_decision = (Decision.APPROVE if p_alt < T_APPROVE
                            else Decision.REJECT if p_alt >= T_REJECT else Decision.HUMAN_REVIEW)
            if decision_correct(alt_decision, defaulted) is not False and alt_decision != trace.decision:
                others = [by_id[o] for o in c.evidence_ids if o != eid]
                blamed += [f"{o.source.value}:{c.field}" for o in others]
    if any(":credit_bureau:" in s.evidence_id for s in bundle.stale):
        blamed.append("credit_bureau:stale_report")
    if not blamed:
        values = resolve(bundle)
        contrib = engine.model.contributions(features_from(values))
        # The feature that pushed hardest in the wrong direction.
        sign = 1 if defaulted else -1    # wrong approve -> features pulling p down are to blame
        worst = min(contrib.items(), key=lambda kv: sign * kv[1])
        blamed.append(f"model:{worst[0]}")
    return sorted(set(blamed))
