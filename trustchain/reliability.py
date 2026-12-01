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

    def snapshot(self, step: int) -> None:
        row = {"step": step}
        for k, b in self.beliefs.items():
            row[k] = round(b.mean, 4)
        self.history.append(row)

    def as_dict(self) -> dict:
        return {k: {"alpha": b.alpha, "beta": b.beta, "mean": round(b.mean, 4),
                    "std": round(b.std, 4)} for k, b in sorted(self.beliefs.items())}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"beliefs": self.as_dict(), "history": self.history}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ReliabilityStore":
        data = json.loads(path.read_text())
        store = cls()
        for k, v in data["beliefs"].items():
            store.beliefs[k] = BetaBelief(v["alpha"], v["beta"])
        store.history = data.get("history", [])
        return store
