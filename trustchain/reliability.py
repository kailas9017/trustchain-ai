"""Learned source reliability, kept per (source, field) as a Beta distribution.

Reliability starts at Beta(2, 2) = 0.5 (no opinion). Every time a real outcome
arrives for an application where two sources disagreed, the feedback loop
asks: "whose value would have predicted this outcome better?" The winner gets
a success (alpha += 1), the loser a failure (beta += 1).

Using a Beta keeps the uncertainty too: 3 wins out of 4 is not as convincing
as 300 out of 400, and the variance tells us that.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .schema import SourceType


@dataclass
class BetaBelief:
    alpha: float = 2.0
    beta: float = 2.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def n(self) -> float:
        return self.alpha + self.beta - 4.0

    @property
    def std(self) -> float:
        a, b = self.alpha, self.beta
        return ((a * b) / ((a + b) ** 2 * (a + b + 1))) ** 0.5


@dataclass
class ReliabilityStore:
    beliefs: dict[str, BetaBelief] = field(default_factory=dict)
    # Learned extra risk (log-odds) carried by a warning sign itself, e.g. "the applicant
    # overstated income" or "the bank statement is missing". Starts at 0 = no effect.
    signal_bias: dict[str, float] = field(default_factory=dict)
    signal_counts: dict[str, int] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)   # for plotting learning curves

    @staticmethod
    def key(source: SourceType | str, field_name: str) -> str:
        s = source.value if isinstance(source, SourceType) else source
        return f"{s}|{field_name}"

    def get(self, source: SourceType | str, field_name: str) -> BetaBelief:
        k = self.key(source, field_name)
        if k not in self.beliefs:
            self.beliefs[k] = BetaBelief()
        return self.beliefs[k]

    def reliability(self, source: SourceType | str, field_name: str) -> float:
        return self.get(source, field_name).mean

    def update(self, winner: SourceType | str, loser: SourceType | str, field_name: str,
               weight: float = 1.0, step: int | None = None) -> None:
        self.get(winner, field_name).alpha += weight
        self.get(loser, field_name).beta += weight
        if step is not None:
            self.snapshot(step)

    def bias(self, signal: str) -> float:
        return self.signal_bias.get(signal, 0.0)

    def update_bias(self, signals: list[str], error: float, lr: float = 0.6) -> None:
        """One online logistic-regression step: error = outcome - predicted probability.

        Each signal's step shrinks as it is seen more often (lr / sqrt(n)), so early
        noisy outcomes don't swing it and the estimate settles down.
        """
        for s in signals:
            n = self.signal_counts.get(s, 0) + 1
            self.signal_counts[s] = n
            self.signal_bias[s] = self.bias(s) + lr * error / (n ** 0.5)

    def snapshot(self, step: int) -> None:
        row = {"step": step}
        for k, b in self.beliefs.items():
            row[k] = round(b.mean, 4)
        for k, v in self.signal_bias.items():
            row[f"bias:{k}"] = round(v, 4)
        self.history.append(row)

    def as_dict(self) -> dict:
        return {k: {"alpha": b.alpha, "beta": b.beta, "mean": round(b.mean, 4),
                    "std": round(b.std, 4)} for k, b in sorted(self.beliefs.items())}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"beliefs": self.as_dict(),
                                    "signal_bias": self.signal_bias,
                                    "signal_counts": self.signal_counts,
                                    "history": self.history}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ReliabilityStore":
        data = json.loads(path.read_text())
        store = cls()
        for k, v in data["beliefs"].items():
            store.beliefs[k] = BetaBelief(v["alpha"], v["beta"])
        store.signal_bias = data.get("signal_bias", {})
        store.signal_counts = data.get("signal_counts", {})
        store.history = data.get("history", [])
        return store
