"""Simulated loan applications with three evidence sources.

Each applicant has a hidden "true" profile. Three sources report on it, each
with its own way of going wrong:

* applicant_form  - self-reported; some applicants inflate their income.
* bank_statement  - accurate income signal, but sometimes not supplied.
* credit_bureau   - credit score and existing debt; sometimes a stale report.

The real outcome (default or not) is generated from the TRUE profile, so a
system that trusts the wrong source makes worse decisions. That is what the
feedback loop has to learn.

Outputs (in --out):
  applications.jsonl  what the decision engine sees (sources only)
  outcomes.csv        real outcomes, revealed later to the feedback loop
  ground_truth.csv    hidden labels for evaluation only (never used by the engine)

Usage:
  python -m trustchain.data.simulate --n 2000 --seed 42 --out data/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# How often each failure happens. Tune these to make the demo harder/easier.
P_INCOME_INFLATED = 0.18     # applicant overstates income on the form
P_BANK_MISSING = 0.12        # no bank statement supplied
P_BUREAU_STALE = 0.10        # credit report is old and out of date
REFERENCE_DATE = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n: int = 2000, seed: int = 42) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    # ---- hidden true profile -------------------------------------------
    age = rng.integers(22, 60, n)
    employment_years = np.clip(rng.gamma(2.0, 3.0, n), 0, age - 20).round(1)
    true_income = np.round(rng.lognormal(np.log(55_000), 0.45, n), -2)          # INR / month
    true_score = np.clip(rng.normal(700, 60, n), 450, 900).round()
    existing_emi = np.round(true_income * rng.beta(2, 8, n), -2)
    tenure_months = rng.choice([12, 24, 36, 48, 60], n)
    annual_rate = 0.13
    r = annual_rate / 12
    annuity = r * (1 + r) ** tenure_months / ((1 + r) ** tenure_months - 1)
    # Applicants ask for a loan whose EMI is 8-45% of their true income.
    target_emi = true_income * rng.uniform(0.08, 0.45, n)
    loan_amount = np.round(target_emi / annuity, -3)
    new_emi = np.round(loan_amount * annuity, -1)

    true_dti = (existing_emi + new_emi) / true_income

    # ---- real outcome, from the TRUE profile ---------------------------
    logit = (
        -2.2
        + 4.5 * (true_dti - 0.35)
        - 0.012 * (true_score - 700)
        - 0.08 * (employment_years - 4)
    )
    p_default = _sigmoid(logit)
    defaulted = rng.random(n) < p_default

    # ---- failure modes --------------------------------------------------
    inflated = rng.random(n) < P_INCOME_INFLATED
    bank_missing = rng.random(n) < P_BANK_MISSING
    bureau_stale = rng.random(n) < P_BUREAU_STALE
    # People who inflate income are a bit riskier in reality too.
    defaulted = defaulted | (inflated & (rng.random(n) < 0.12))

    applications: list[dict] = []
    for i in range(n):
        app_id = f"APP-{i:05d}"
        submitted = REFERENCE_DATE - timedelta(days=int(rng.integers(0, 30)))

        stated_income = true_income[i] * (rng.uniform(1.3, 1.9) if inflated[i] else rng.normal(1.0, 0.03))
        form = {
            "record_id": f"FORM-{i:05d}",
            "observed_at": submitted.isoformat(),
            "monthly_income": float(round(stated_income, -2)),
            "employment_years": float(employment_years[i]),
            "age": int(age[i]),
            "loan_amount": float(loan_amount[i]),
            "tenure_months": int(tenure_months[i]),
            "new_emi": float(new_emi[i]),
        }

        bank = None
        if not bank_missing[i]:
            bank = {
                "record_id": f"BANK-{i:05d}",
                "observed_at": (submitted - timedelta(days=int(rng.integers(1, 20)))).isoformat(),
                "avg_monthly_credit": float(round(true_income[i] * rng.normal(1.0, 0.05), -2)),
                "avg_monthly_emi_debits": float(round(existing_emi[i] * rng.normal(1.0, 0.04), -2)),
                "months_covered": 6,
            }

        if bureau_stale[i]:
            report_age = int(rng.integers(300, 720))
            # Old report: score was better back then, and newer loans are missing.
            score = true_score[i] + rng.normal(55, 15)
            emi = existing_emi[i] * rng.uniform(0.3, 0.7)
        else:
            report_age = int(rng.integers(1, 45))
            score = true_score[i] + rng.normal(0, 8)
            emi = existing_emi[i] * rng.normal(1.0, 0.03)
        bureau = {
            "record_id": f"CIB-{i:05d}",
            "observed_at": (submitted - timedelta(days=report_age)).isoformat(),
            "credit_score": float(np.clip(round(score), 300, 900)),
            "existing_emi": float(round(emi, -2)),
        }

        applications.append({
            "application_id": app_id,
            "submitted_at": submitted.isoformat(),
            "sources": {"applicant_form": form, "bank_statement": bank, "credit_bureau": bureau},
        })

    ids = [a["application_id"] for a in applications]
    outcomes = pd.DataFrame({"application_id": ids, "defaulted": defaulted.astype(int)})
    ground_truth = pd.DataFrame({
        "application_id": ids,
        "true_monthly_income": true_income,
        "true_credit_score": true_score,
        "true_existing_emi": existing_emi,
        "true_dti": true_dti.round(4),
        "p_default": p_default.round(4),
        "income_inflated": inflated.astype(int),
        "bank_missing": bank_missing.astype(int),
        "bureau_stale": bureau_stale.astype(int),
    })
    return applications, outcomes, ground_truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    apps, outcomes, gt = simulate(args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "applications.jsonl", "w") as f:
        for a in apps:
            f.write(json.dumps(a) + "\n")
    outcomes.to_csv(args.out / "outcomes.csv", index=False)
    gt.to_csv(args.out / "ground_truth.csv", index=False)

    print(f"Wrote {len(apps)} applications to {args.out}/")
    print(f"  default rate      : {outcomes.defaulted.mean():.1%}")
    print(f"  income inflated   : {gt.income_inflated.mean():.1%}")
    print(f"  bank stmt missing : {gt.bank_missing.mean():.1%}")
    print(f"  bureau stale      : {gt.bureau_stale.mean():.1%}")


if __name__ == "__main__":
    main()
