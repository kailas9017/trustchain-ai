# TrustChain AI: a self-auditing decision engine

[![tests](https://github.com/kailas9017/trustchain-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/kailas9017/trustchain-ai/actions/workflows/tests.yml)

**SNH'26 · AI track · Problem statement 5 (TrustChain AI)**

**Live demo:** https://trustchain-ai-x8xp.onrender.com (free tier: the first load after a quiet spell can take about a minute)

Most AI systems give a bare verdict. TrustChain AI gives a verdict **plus its full audit trail**:
which evidence was used, where every fact came from, which sources disagreed, what was missing,
how uncertain the system is, which policy rules applied, and what really happened afterwards.
When outcomes come in, it **learns which sources to trust**, and that changes how confident it
is the next time.

The demo domain is **loan approval**. Every application has three sources that can each go wrong:

| Source | How it goes wrong |
|---|---|
| Applicant form | some applicants overstate their income |
| Bank statement | sometimes not supplied |
| Credit bureau | sometimes an old report that misses recent loans |

Nobody tells the engine which source is lying. It works that out from outcomes.

---

## Results

### Main run (1,200 streamed decisions, applications with conflicting evidence)

| Metric | Static (never learns) | TrustChain (feedback loop) | Change |
|---|---|---|---|
| Bad loans approved ↓ | 16 | 10 | -38% |
| Approved although true figures break policy ↓ | 6 | 1 | -83% |
| Calibration error (ECE) ↓ | 0.133 | 0.053 | -60% |
| Brier score ↓ | 0.190 | 0.179 | -6% |
| Sent to human review ↓ | 0.476 | 0.433 | -9% |
| Business cost per 100 applications ↓ | 12.71 | 12.73 | +0% |
| Good customers rejected ↓ | 24 | 53 | +121% |

Business cost assumes: approving a loan that defaults = 1.0, rejecting someone who would have
repaid = 0.25, a human review = 0.10. The learning engine rejects more people who went on to
repay. Their verified figures break the bank's own DTI rule, which the static engine missed
because it believed the inflated income. "Policy breaches" is checked against hidden true
values that the engine never sees.

**What it learned, without being told** (all trust starts at 0.50):

| | Trust | | Trust |
|---|---|---|---|
| applicant form · income | **0.29** | bank statement · income | **0.71** |
| credit bureau · existing EMI | **0.28** | bank statement · existing EMI | **0.72** |

It also learned that the warning signs carry risk of their own (log-odds added to P(default)):
form income higher than bank **+0.66**,
stale credit report **+0.46**,
bank statement missing **+0.40**.
People who overstate income are riskier than even their verified numbers say.

Conflict detection checked against the hidden ground truth: income inflation recall 100%
(false positive rate ~1%), stale reports 100%.

### Is it luck? Five independently generated datasets (all applications, mean ± std)

| Metric | Static | TrustChain | TrustChain better in |
|---|---|---|---|
| Bad loans approved ↓ | 54.0 ± 3.6 | 44.6 ± 5.2 | 5/5 |
| Approved policy breaches ↓ | 18.2 ± 5.4 | 10.4 ± 0.8 | 4/5 |
| Calibration error (ECE) ↓ | 0.049 ± 0.009 | 0.034 ± 0.013 | 4/5 |
| Brier score ↓ | 0.149 ± 0.004 | 0.145 ± 0.003 | 5/5 |
| Business cost per 100 ↓ | 12.48 ± 0.44 | 12.32 ± 0.52 | 3/5 |
| Good customers rejected ↓ | 257.4 ± 12.8 | 288.2 ± 13.9 | 0/5 |

### Real-outcome check: UCI German Credit (1,000 real applicants, real outcomes)

The applicants and whether they repaid are real. Only the three sources and their failures are
simulated on top (`trustchain/data/german.py`). Risk-model AUC on held-out real outcomes: **0.71**.

| Metric | Static | TrustChain | TrustChain better in |
|---|---|---|---|
| Calibration error (ECE) ↓ | 0.067 ± 0.012 | 0.060 ± 0.012 | 5/5 |
| Brier score ↓ | 0.181 ± 0.007 | 0.181 ± 0.006 | 3/5 |
| Approved policy breaches ↓ | 6.8 ± 2.0 | 5.0 ± 2.1 | 3/5 |
| Bad loans approved ↓ | 14.4 ± 3.4 | 14.2 ± 3.1 | 2/5 |
| Business cost per 100 ↓ | 13.08 ± 0.36 | 13.16 ± 0.36 | 0/5 |

**Honest reading:** on real data the engine still learns that stale bureau reports carry extra
risk, and calibration improves in every run. But income barely predicts default in this
dataset, so outcomes cannot tell the two income sources apart: trust stays near 0.5 with wide
uncertainty, and decisions are unchanged within noise. The engine does not claim to have learned
what the data cannot show. The gains above depend on the disputed field actually mattering for
the outcome.

Everything is reproducible:

```bash
python -m trustchain.simulate_stream            # main run (seed 42)
python -m trustchain.evaluate --seeds 5         # five fresh simulated datasets
python -m trustchain.evaluate --seeds 5 --german  # five shuffles of German Credit
```

---

## Deliverables → where they are

| Required | Implementation |
|---|---|
| Decision engine | `trustchain/engine.py`: resolve fields → risk model → sensitivity → policy → confidence → decision |
| Evidence graph | `trustchain/graph.py`: sources → facts → fields → decision, with conflict and missing edges |
| Confidence mechanism | `engine.evidence_quality` × `engine.model_confidence`; conflicts cost less once trust is learned |
| Audit trail | `trustchain/schema.py` (`DecisionTrace`), stored in SQLite by `trustchain/store.py` |
| Outcome feedback loop | `trustchain/feedback.py` + `trustchain/reliability.py` (Beta trust per source and field) |
| Error attribution | `feedback.attribute_error`: names the source whose value led a wrong decision |
| Evaluation | `trustchain/simulate_stream.py` (cost, calibration, policy breaches), `trustchain/evaluate.py` (multi-seed), `trustchain/data/german.py` (real outcomes) |

### The machine-readable trace

Each decision produces one JSON `DecisionTrace` with:
`evidence` (value, source, record ID, observed date, trust) · `conflicts` · `missing` · `stale` ·
`reasoning` (steps linked to evidence IDs) · `uncertainty` (P(default), evidence quality, final
confidence) · `policy_checks` · `decision` · `outcome` (filled in later, with error attribution).

---

## How it works

```
application ──► evidence extraction ──► conflict / missing / stale detection
                                                   │
                     learned trust ──► field resolution (trust-weighted)
                          ▲                        │
                          │                   risk model ──► P(default) + feature contributions
                          │                        │
                          │                  sensitivity (believe each source alone)
                          │                        │
                          │                  policy checks ──► confidence ──► decision
                          │                                                   │
                          └──── feedback loop ◄── real outcome ◄──────────────┘
                                (log-loss per source version → Beta update, error attribution)
```

1. **Evidence extraction.** Every fact gets its source, record ID, date and current trust.
2. **Conflicts, gaps, staleness.** Fields reported by more than one source are cross-checked
   (income: form vs bank; existing EMI: bank vs bureau). Missing documents and old reports are flagged.
3. **Resolution.** Conflicting values are combined, weighted by the squared odds of learned trust.
   Stale facts count for 30%.
4. **Risk model.** Logistic regression trained only on past applications whose sources fully agreed.
   It is well calibrated and its per-feature contributions explain each prediction.
5. **Sensitivity.** P(default) is recomputed believing each conflicting source alone. If the
   decision flips and evidence quality is low, a human decides.
6. **Policy.** Hard rules (credit score ≥ 600, DTI ≤ 55%, ≥ 1 year employment) reject.
   Verification rules (bank-verified income above ₹10 lakh, credit report < 180 days) send to review.
7. **Confidence.** Evidence quality starts at 1 and is reduced by each conflict (by severity ×
   how unsure we are about whom to trust), missing bank statement, and stale report.
   Final confidence = evidence quality × distance from the decision thresholds.
8. **Feedback.** When an outcome arrives, each conflicting source's version is scored against what
   happened (log-loss, a proper scoring rule). The better source gets Beta pseudo-counts in
   proportion to how much better it did. Over many outcomes, the honest source wins.
9. **Warning-sign risk.** Each warning sign (form income higher than bank, missing bank
   statement, stale report…) has a learned log-odds term, updated online from outcomes
   (one logistic-regression step per outcome, shrinking step size). It is added to the model's
   P(default), so "this person overstated income" can count against them by itself.
10. **Error attribution.** For a wrong decision, if swapping in the other source's value would have
   given the right decision, the source we relied on is blamed. Otherwise the model feature that
   pushed hardest the wrong way is named.

Decision thresholds: approve if P(default) < 15%, reject if ≥ 40%, human review in between.

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m trustchain.data.simulate        # generate data (also done automatically on first start)
python -m trustchain.simulate_stream      # replay 1,200 decisions with feedback, write report
streamlit run app.py                      # UI  -> http://localhost:8501
uvicorn api:app --reload                  # API -> http://localhost:8000/docs
pytest -q                                 # tests (7)
```

Optional: copy `.env.example` to `.env` and add a `GEMINI_API_KEY` to get an
"Explain in plain English" button. The LLM only rewrites the existing trace; it never makes or
changes a decision. Everything works without it.

### API

| Method | Path | What it does |
|---|---|---|
| POST | `/decide` | decide on an application JSON, returns the full trace |
| POST | `/decide/{application_id}` | decide on a stored application |
| GET | `/traces/{trace_id}` | fetch a trace |
| POST | `/outcome` | `{trace_id, defaulted}`: records the outcome, updates trust, attributes errors |
| GET | `/reliability` | current learned trust per source and field |
| GET | `/report` | static vs learning metrics |

---

## Project layout

```
trustchain/
  data/simulate.py      simulated applications, 3 sources, injected failures, outcomes
  schema.py             DecisionTrace and friends (pydantic)
  evidence.py           evidence + provenance, conflicts, missing, stale
  engine.py             resolution, risk model, sensitivity, policy, confidence, decision
  reliability.py        Beta trust per (source, field)
  feedback.py           outcome loop and error attribution
  store.py              SQLite audit trail
  graph.py              evidence graph (networkx → pyvis)
  data/german.py        real-outcome benchmark on UCI German Credit
  simulate_stream.py    end-to-end replay and evaluation
  evaluate.py           multi-seed robustness check
  llm.py                optional Gemini plain-English summary
  service.py            shared setup for UI and API
app.py                  Streamlit UI
api.py                  FastAPI
tests/                  pytest
```

## Limitations and next steps

- The main data is simulated so that the ground truth is known and the evaluation is honest.
  The German Credit check uses real outcomes, but its sources are still simulated; a dataset
  with genuinely conflicting real documents would be the real test.
- Trust is learned per (source, field). Per-segment trust (e.g. self-employed applicants) is a
  natural next step.
- The risk model is deliberately simple and explainable; a gradient-boosted model with SHAP could
  replace it behind the same interface.

## Disclosure of tools

Built during the SNH'26 build phase (1-6 Dec 2026). Dataset: Statlog (German Credit Data),
UCI Machine Learning Repository, CC BY 4.0. Open-source libraries: scikit-learn, numpy,
pandas, pydantic, networkx, pyvis, streamlit, plotly, fastapi. Optional external API: Google
Gemini (plain-English summaries only). AI coding assistance (Claude) was used during
development; the design and every module are explained above.
