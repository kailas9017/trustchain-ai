"""Robustness check: repeat the whole experiment on several independently generated datasets.

Each seed generates new applicants, trains a new risk model and replays a new stream.
We report mean ± std of static vs learning, so the gains are not one lucky draw.

Usage:
  python -m trustchain.evaluate --seeds 5
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from .data.simulate import simulate
from .simulate_stream import run

METRICS = ["brier", "logloss", "ece", "cost_per_100", "bad_loans_approved",
           "good_customers_rejected", "approved_policy_breaches", "human_review_rate"]


def one_seed(seed: int, n: int = 2000, german: bool = False) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        if german:
            from .data.german import HISTORY, build
            apps, outcomes, gt = build(seed)
        else:
            apps, outcomes, gt = simulate(n, seed)
        with open(d / "applications.jsonl", "w") as f:
            for a in apps:
                f.write(json.dumps(a) + "\n")
        outcomes.to_csv(d / "outcomes.csv", index=False)
        gt.to_csv(d / "ground_truth.csv", index=False)
        if german:
            return run(d, d, n_history=HISTORY, batch=100)
        return run(d, d)


def evaluate(seeds: list[int], german: bool = False) -> dict:
    runs = [one_seed(s, german=german) for s in seeds]
    out: dict = {"seeds": seeds, "dataset": "german_credit" if german else "simulated"}
    for subset in ("overall", "conflicted"):
        out[subset] = {}
        for m in METRICS:
            s = np.array([r[subset]["static"][m] for r in runs], dtype=float)
            l = np.array([r[subset]["learning"][m] for r in runs], dtype=float)
            out[subset][m] = {
                "static_mean": round(float(s.mean()), 4), "static_std": round(float(s.std()), 4),
                "learning_mean": round(float(l.mean()), 4), "learning_std": round(float(l.std()), 4),
                "learning_better_in": int((l < s).sum()), "n_seeds": len(seeds),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--german", action="store_true", help="use the real-outcome German Credit benchmark")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or Path("data/robustness_german.json" if args.german else "data/robustness.json")
    res = evaluate(list(range(101, 101 + args.seeds)), german=args.german)
    args.out = out
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    for subset in ("overall", "conflicted"):
        print(f"\n{res['dataset']} / {subset}")
        for m, v in res[subset].items():
            print(f"  {m:24s} static {v['static_mean']:8.4f} ± {v['static_std']:.4f}   "
                  f"learning {v['learning_mean']:8.4f} ± {v['learning_std']:.4f}   "
                  f"(lower in {v['learning_better_in']}/{v['n_seeds']})")


if __name__ == "__main__":
    main()
