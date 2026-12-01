"""End-to-end run: train, decide, reveal outcomes, learn, measure.

  history  (first N_HISTORY apps) -> train the risk model on verified records
  stream   (the rest, in batches) -> decide; then outcomes arrive; feedback updates trust

Two engines see the same stream:
  * static   - never learns (reliability stays 0.5 for every source)
  * learning - uses the feedback loop

We report, per batch and overall, how well each one's P(default) matches reality
(Brier score, log-loss, ECE) on applications that had conflicting evidence, plus
decision accuracy and how often a human is needed.

Usage:
  python -m trustchain.simulate_stream --data data/ --out data/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import TrustChainEngine, train_risk_model
from .feedback import apply_outcome, decision_correct
from .reliability import ReliabilityStore
from .schema import Decision
from .store import TraceStore

N_HISTORY = 800
BATCH = 100


def load(data_dir: Path) -> tuple[list[dict], dict[str, int]]:
    apps = [json.loads(l) for l in open(data_dir / "applications.jsonl")]
    out = pd.read_csv(data_dir / "outcomes.csv")
    return apps, dict(zip(out.application_id, out.defaulted))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def metrics(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {}
    p, y = rows.p.to_numpy(), rows.y.to_numpy()
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    auto = rows[rows.decision != Decision.HUMAN_REVIEW.value]
    return {
        "n": int(len(rows)),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "logloss": round(float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))), 4),
        "ece": round(ece(p, y), 4),
        "mean_p": round(float(p.mean()), 4),
        "default_rate": round(float(y.mean()), 4),
        "human_review_rate": round(float((rows.decision == Decision.HUMAN_REVIEW.value).mean()), 4),
        "auto_accuracy": round(float(auto.correct.mean()), 4) if len(auto) else None,
        "approved_default_rate": round(float(rows[rows.decision == "approve"].y.mean()), 4)
        if (rows.decision == "approve").any() else None,
    }


def run(data_dir: Path, out_dir: Path, n_history: int = N_HISTORY, batch: int = BATCH) -> dict:
    apps, outcomes = load(data_dir)
    history, stream = apps[:n_history], apps[n_history:]
    model = train_risk_model(history, outcomes)

    static = TrustChainEngine(model=model, reliability=ReliabilityStore())
    learning = TrustChainEngine(model=model, reliability=ReliabilityStore())
    for src, fld in [("applicant_form", "monthly_income"), ("bank_statement", "monthly_income"),
                     ("bank_statement", "existing_emi"), ("credit_bureau", "existing_emi")]:
        learning.reliability.get(src, fld)          # start every curve at 0.5
    learning.reliability.snapshot(0)

    db_path = out_dir / "traces.db"
    if db_path.exists():
        db_path.unlink()
    store = TraceStore(db_path)

    rows = []
    for b, start in enumerate(range(0, len(stream), batch), start=1):
        chunk = stream[start:start + batch]
        decided = []
        for app in chunk:
            ts, tl = static.decide(app), learning.decide(app)
            decided.append((app, ts, tl))
        # Outcomes for this batch arrive after the whole batch is decided.
        for app, ts, tl in decided:
            y = outcomes[app["application_id"]]
            apply_outcome(learning, app, tl, bool(y))
            store.save(tl, batch=b)
            for name, t in (("static", ts), ("learning", tl)):
                rows.append({
                    "engine": name, "batch": b, "application_id": app["application_id"],
                    "p": t.uncertainty.model_probability, "y": y,
                    "decision": t.decision.value,
                    "correct": decision_correct(t.decision, bool(y)),
                    "conflicted": len(t.conflicts) > 0,
                    "quality": t.uncertainty.evidence_quality,
                    "confidence": t.uncertainty.final_confidence,
                })
        learning.reliability.snapshot(b)

    df = pd.DataFrame(rows)
    report = {"overall": {}, "conflicted": {}, "per_batch": [], "reliability": learning.reliability.as_dict(),
              "reliability_history": learning.reliability.history,
              "config": {"n_history": n_history, "batch": batch, "n_stream": len(stream)}}
    for eng in ("static", "learning"):
        d = df[df.engine == eng]
        report["overall"][eng] = metrics(d)
        report["conflicted"][eng] = metrics(d[d.conflicted])
    for b in sorted(df.batch.unique()):
        row = {"batch": int(b)}
        for eng in ("static", "learning"):
            m = metrics(df[(df.engine == eng) & (df.batch == b) & df.conflicted])
            row[f"{eng}_brier"] = m.get("brier")
            row[f"{eng}_logloss"] = m.get("logloss")
        report["per_batch"].append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    df.to_csv(out_dir / "stream_results.csv", index=False)
    learning.reliability.save(out_dir / "reliability.json")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    r = run(args.data, args.out)
    print(json.dumps({"overall": r["overall"], "conflicted": r["conflicted"],
                      "reliability": r["reliability"]}, indent=2))


if __name__ == "__main__":
    main()
