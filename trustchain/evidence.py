"""Turn raw source documents into Evidence, then find conflicts, gaps and stale facts.

This is the first stage of the audit: before any decision is made, we know
exactly which facts came from where, which sources disagree, and what is missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

from .schema import (
    Conflict,
    Evidence,
    MissingInfo,
    Severity,
    SourceType,
    StaleEvidence,
)

# Which raw field in which source maps to which canonical field.
FIELD_MAP: dict[SourceType, dict[str, str]] = {
    SourceType.APPLICANT_FORM: {
        "monthly_income": "monthly_income",
        "employment_years": "employment_years",
        "age": "age",
        "loan_amount": "loan_amount",
        "tenure_months": "tenure_months",
        "new_emi": "new_emi",
    },
    SourceType.BANK_STATEMENT: {
        "avg_monthly_credit": "monthly_income",
        "avg_monthly_emi_debits": "existing_emi",
    },
    SourceType.CREDIT_BUREAU: {
        "credit_score": "credit_score",
        "existing_emi": "existing_emi",
    },
}

# Fields that more than one source reports, with (medium, high) gap thresholds.
CROSS_CHECKS: dict[str, tuple[float, float]] = {
    "monthly_income": (0.15, 0.30),
    "existing_emi": (0.25, 0.40),
}

MAX_AGE_DAYS: dict[SourceType, int] = {
    SourceType.APPLICANT_FORM: 60,
    SourceType.BANK_STATEMENT: 90,
    SourceType.CREDIT_BUREAU: 180,
}

ReliabilityFn = Callable[[SourceType, str], float]


def _no_opinion(source: SourceType, field_name: str) -> float:
    """Default reliability before the feedback loop has learned anything."""
    return 0.5


@dataclass
class EvidenceBundle:
    application_id: str
    submitted_at: datetime
    evidence: list[Evidence] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    missing: list[MissingInfo] = field(default_factory=list)
    stale: list[StaleEvidence] = field(default_factory=list)

    def by_field(self, name: str) -> list[Evidence]:
        return [e for e in self.evidence if e.field == name]

    def get(self, name: str, source: SourceType) -> Optional[Evidence]:
        for e in self.evidence:
            if e.field == name and e.source == source:
                return e
        return None


def extract_evidence(
    application: dict[str, Any],
    reliability: Optional[ReliabilityFn] = None,
) -> EvidenceBundle:
    """Build the full evidence bundle for one application.

    `reliability(source, field)` returns the current learned trust (0..1).
    """
    reliability = reliability or _no_opinion
    app_id = application["application_id"]
    submitted = datetime.fromisoformat(application["submitted_at"])
    bundle = EvidenceBundle(application_id=app_id, submitted_at=submitted)

    for source in SourceType:
        record = application["sources"].get(source.value)
        if record is None:
            for canon in sorted(set(FIELD_MAP[source].values())):
                bundle.missing.append(MissingInfo(
                    field=canon,
                    expected_source=source,
                    reason=f"{source.value} was not supplied",
                    impact=Severity.HIGH if canon == "monthly_income" else Severity.MEDIUM,
                ))
            continue

        observed = datetime.fromisoformat(record["observed_at"])
        for raw, canon in FIELD_MAP[source].items():
            if record.get(raw) is None:
                bundle.missing.append(MissingInfo(
                    field=canon, expected_source=source,
                    reason=f"{raw} absent in {record['record_id']}", impact=Severity.MEDIUM,
                ))
                continue
            ev = Evidence(
                evidence_id=f"{app_id}:{source.value}:{canon}",
                field=canon,
                value=record[raw],
                source=source,
                source_record_id=record["record_id"],
                observed_at=observed,
                source_reliability=round(reliability(source, canon), 4),
            )
            bundle.evidence.append(ev)

        age_days = (submitted - observed).days
        if age_days > MAX_AGE_DAYS[source]:
            for ev in bundle.evidence:
                if ev.source == source:
                    bundle.stale.append(StaleEvidence(
                        evidence_id=ev.evidence_id, age_days=age_days,
                        max_age_days=MAX_AGE_DAYS[source],
                    ))

    bundle.conflicts = detect_conflicts(bundle)
    return bundle


def _relative_gap(a: float, b: float) -> float:
    hi, lo = max(a, b), min(a, b)
    if hi <= 0:
        return 0.0
    return (hi - lo) / hi


def detect_conflicts(bundle: EvidenceBundle) -> list[Conflict]:
    conflicts: list[Conflict] = []
    for name, (med, high) in CROSS_CHECKS.items():
        items = bundle.by_field(name)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                gap = _relative_gap(float(a.value), float(b.value))
                if gap < med:
                    continue
                sev = Severity.HIGH if gap >= high else Severity.MEDIUM
                hi_src = a if float(a.value) > float(b.value) else b
                conflicts.append(Conflict(
                    field=name,
                    evidence_ids=[a.evidence_id, b.evidence_id],
                    values={a.source.value: a.value, b.source.value: b.value},
                    relative_gap=round(gap, 3),
                    severity=sev,
                    note=(f"{hi_src.source.value} reports {name} {gap:.0%} higher "
                          f"than the other source"),
                ))
    return conflicts
