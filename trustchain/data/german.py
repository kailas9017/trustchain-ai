"""Semi-synthetic benchmark on REAL applicants and REAL outcomes (UCI German Credit).

What is real: the 1,000 applicants (loan amount, duration, instalment rate, age,
employment, checking account, credit history, savings, existing credits) and whether
each one actually turned out to be a good or bad credit risk.

What is simulated: the three evidence sources and how they go wrong. The dataset has
one record per person, so we split each person's real attributes across an applicant
form, a bank statement and a credit bureau report, then inject the same failures as the
fully simulated data (inflated income on the form, missing bank statements, stale bureau
reports). This tests whether the audit and feedback loop still help when the outcomes
come from the real world rather than from our own formula.

Field mapping (fixed in advance, no outcome labels used):
  monthly instalment = amount / duration
  monthly income     = instalment / midpoint of the instalment-rate band (% of income)
  existing EMI       = 0.5 x instalment for each other credit at this bank
  credit score       = a bureau scorecard (logistic regression on checking account, credit
                       history, savings, other debtors, property, housing) fitted ONLY on
                       the first `history` applicants, then scaled to 300-900
  employment years   = midpoint of the employment band

Source: Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository,
https://doi.org/10.24432/C5NC77 (CC BY 4.0). CSV copy with readable labels:
https://github.com/selva86/datasets (GermanCredit.csv).

Usage:
  python -m trustchain.data.german --out data/german/
  python -m trustchain.data.german --run      # build + replay the stream + print results
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .simulate import P_BANK_MISSING, P_BUREAU_STALE, P_INCOME_INFLATED, REFERENCE_DATE

CSV = Path(__file__).resolve().parent / "german_credit.csv"

RATE_MID = {1: 0.15, 2: 0.225, 3: 0.30, 4: 0.40}   # instalment as share of disposable income
EMPLOYMENT_YEARS = {"unemployed": 0.0, "... < 1 year": 0.5, "1 <= ... < 4 years": 2.5,
                    "4 <= ... < 7 years": 5.5, "... >= 7 years": 9.0}
BUREAU_COLUMNS = ["status", "credit_history", "savings", "other_debtors", "property", "housing"]
HISTORY = 400   # applicants the bureau scorecard and the risk model may learn from


def bureau_score(df: pd.DataFrame, history: int) -> np.ndarray:
    """Credit-bureau style score, fitted on the history rows only (no peeking at the stream)."""
    from sklearn.linear_model import LogisticRegression

    X = pd.get_dummies(df[BUREAU_COLUMNS].astype(str), drop_first=False).astype(float)
    bad = (df.credit_risk == 0).astype(int)
    lr = LogisticRegression(C=0.5, max_iter=2000).fit(X.iloc[:history], bad.iloc[:history])
    z = lr.decision_function(X)                      # log-odds of being a bad risk
    mu, sd = z[:history].mean(), z[:history].std()
    return np.clip(700 - 60 * (z - mu) / sd, 300, 900).round()


def build(seed: int = 42, csv: Path = CSV, history: int = HISTORY
          ) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    df = pd.read_csv(csv).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)

    instalment = df.amount / df.duration
    income = (instalment / df.installment_rate.map(RATE_MID)).round(0)
    existing = (0.5 * instalment * (df.number_credits - 1)).round(0)
    score = bureau_score(df, history)
    employment = df.employment_duration.map(EMPLOYMENT_YEARS).astype(float)
    defaulted = (df.credit_risk == 0).astype(int)        # credit_risk: 1 = good, 0 = bad

    inflated = rng.random(n) < P_INCOME_INFLATED
    bank_missing = rng.random(n) < P_BANK_MISSING
    bureau_stale = rng.random(n) < P_BUREAU_STALE

    apps = []
    for i in range(n):
        app_id = f"GER-{i:04d}"
        submitted = REFERENCE_DATE - timedelta(days=int(rng.integers(0, 30)))
        stated = income[i] * (rng.uniform(1.3, 1.9) if inflated[i] else rng.normal(1.0, 0.03))
        form = {"record_id": f"FORM-{app_id}", "observed_at": submitted.isoformat(),
                "monthly_income": float(round(stated)), "employment_years": float(employment[i]),
                "age": int(df.age[i]), "loan_amount": float(df.amount[i]),
                "tenure_months": int(df.duration[i]), "new_emi": float(round(instalment[i]))}
        bank = None if bank_missing[i] else {
            "record_id": f"BANK-{app_id}",
            "observed_at": (submitted - timedelta(days=int(rng.integers(1, 20)))).isoformat(),
            "avg_monthly_credit": float(round(income[i] * rng.normal(1.0, 0.05))),
            "avg_monthly_emi_debits": float(round(existing[i] * rng.normal(1.0, 0.04))),
            "months_covered": 6}
        if bureau_stale[i]:
            age_days, s, e = int(rng.integers(300, 720)), score[i] + rng.normal(55, 15), existing[i] * rng.uniform(0.3, 0.7)
        else:
            age_days, s, e = int(rng.integers(1, 45)), score[i] + rng.normal(0, 8), existing[i] * rng.normal(1.0, 0.03)
        bureau = {"record_id": f"CIB-{app_id}",
                  "observed_at": (submitted - timedelta(days=age_days)).isoformat(),
                  "credit_score": float(np.clip(round(s), 300, 900)), "existing_emi": float(round(e))}
        apps.append({"application_id": app_id, "submitted_at": submitted.isoformat(),
                     "sources": {"applicant_form": form, "bank_statement": bank, "credit_bureau": bureau}})

    ids = [a["application_id"] for a in apps]
    outcomes = pd.DataFrame({"application_id": ids, "defaulted": defaulted})
    gt = pd.DataFrame({"application_id": ids, "true_monthly_income": income, "true_credit_score": score,
                       "true_existing_emi": existing, "income_inflated": inflated.astype(int),
                       "bank_missing": bank_missing.astype(int), "bureau_stale": bureau_stale.astype(int)})
    return apps, outcomes, gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/german"))
    ap.add_argument("--run", action="store_true", help="also replay the stream and print results")
    args = ap.parse_args()
    apps, outcomes, gt = build(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "applications.jsonl", "w") as f:
        for a in apps:
            f.write(json.dumps(a) + "\n")
    outcomes.to_csv(args.out / "outcomes.csv", index=False)
    gt.to_csv(args.out / "ground_truth.csv", index=False)
    print(f"Wrote {len(apps)} real applicants to {args.out}/ (bad-risk rate {outcomes.defaulted.mean():.1%})")
    if args.run:
        from ..simulate_stream import run
        r = run(args.out, args.out, n_history=HISTORY, batch=100)
        for subset in ("overall", "conflicted"):
            print(subset)
            for eng in ("static", "learning"):
                m = r[subset][eng]
                print(f"  {eng:9s} brier {m['brier']:.4f}  ece {m['ece']:.4f}  cost/100 {m['cost_per_100']:.2f}  "
                      f"bad approved {m['bad_loans_approved']}  good rejected {m['good_customers_rejected']}  "
                      f"review {m['human_review_rate']:.1%}")


if __name__ == "__main__":
    main()
