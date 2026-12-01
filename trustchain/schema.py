"""Machine-readable decision trace for TrustChain AI.

Every decision the engine makes is stored as one DecisionTrace. The trace
records the evidence used (with provenance), conflicts between sources,
missing information, the reasoning steps, uncertainty, policy checks, the
decision itself, and, once known, the real-world outcome.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SourceType(str, Enum):
    APPLICANT_FORM = "applicant_form"
    BANK_STATEMENT = "bank_statement"
    CREDIT_BUREAU = "credit_bureau"


class Evidence(BaseModel):
    """One fact, from one source, with where and when it came from."""

    evidence_id: str
    field: str                      # e.g. "monthly_income"
    value: Any
    source: SourceType
    source_record_id: str           # provenance: which document/record
    observed_at: datetime           # when the source produced this fact
    source_reliability: float = Field(0.5, ge=0, le=1)  # learned over time


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Conflict(BaseModel):
    """Two or more pieces of evidence that disagree about the same field."""

    field: str
    evidence_ids: list[str]
    values: dict[str, Any]          # source -> value
    relative_gap: float             # e.g. 0.45 = 45% disagreement
    severity: Severity
    note: str


class MissingInfo(BaseModel):
    field: str
    expected_source: SourceType
    reason: str
    impact: Severity


class StaleEvidence(BaseModel):
    evidence_id: str
    age_days: int
    max_age_days: int


class PolicyCheck(BaseModel):
    rule_id: str
    description: str
    passed: Optional[bool]          # None = could not be evaluated
    detail: str


class ReasoningStep(BaseModel):
    step: int
    statement: str
    evidence_ids: list[str] = []


class Decision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    HUMAN_REVIEW = "human_review"


class Uncertainty(BaseModel):
    model_probability: Optional[float] = None   # P(default) from the model on resolved values
    risk_signals: list[str] = []                # warning signs present (conflict, stale, missing)
    signal_adjustment: float = 0.0              # learned log-odds those signs add
    adjusted_probability: Optional[float] = None  # P(default) used for the decision
    evidence_quality: Optional[float] = None    # 0..1, penalised by conflicts/missing
    final_confidence: Optional[float] = None    # confidence in the decision
    notes: list[str] = []


class Outcome(BaseModel):
    """What actually happened, filled in later by the feedback loop."""

    defaulted: bool
    recorded_at: datetime = Field(default_factory=utcnow)
    decision_was_correct: Optional[bool] = None
    attributed_sources: list[str] = []          # error attribution


class DecisionTrace(BaseModel):
    trace_id: str
    application_id: str
    created_at: datetime = Field(default_factory=utcnow)
    evidence: list[Evidence] = []
    conflicts: list[Conflict] = []
    missing: list[MissingInfo] = []
    stale: list[StaleEvidence] = []
    reasoning: list[ReasoningStep] = []
    uncertainty: Uncertainty = Field(default_factory=Uncertainty)
    policy_checks: list[PolicyCheck] = []
    decision: Optional[Decision] = None
    outcome: Optional[Outcome] = None
