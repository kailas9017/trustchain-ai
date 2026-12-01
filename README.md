# TrustChain AI: a self-auditing decision engine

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

## Results (1,200 streamed decisions, applications with conflicting evidence)

| Metric | Static (never learns) | TrustChain (feedback loop) | Change |
|---|---|---|---|
| Brier score ↓ | 0.190 | 0.179 | −5% |
| Log-loss ↓ | 0.590 | 0.556 | −6% |
| Calibration error (ECE) ↓ | 0.133 | 0.094 | −29% |
| Sent to human review ↓ | 47.7% | 33.9% | −29% |

Learned trust after the stream (started at 0.50 for everyone):

| Field | Trust in source A | Trust in source B |
|---|---|---|
| monthly income | applicant form **0.29** | bank statement **0.71** |
| existing EMI | credit bureau **0.27** | bank statement **0.73** |

Conflict detection checked against the hidden ground truth: income inflation recall 100%
(false positive rate ~1%), stale reports 100%.

Numbers are reproducible: `python -m trustchain.simulate_stream` (seed 42).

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
9. **Error attribution.** For a wrong decision, if swapping in the other source's value would have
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
pytest -q                                 # tests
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
  simulate_stream.py    end-to-end replay and evaluation
  llm.py                optional Gemini plain-English summary
  service.py            shared setup for UI and API
app.py                  Streamlit UI
api.py                  FastAPI
tests/                  pytest
```

## Limitations and next steps

- Data is simulated so that the ground truth is known and the evaluation is honest. Swapping in a
  real dataset only needs a loader that produces the same application JSON.
- Trust is learned per (source, field). Per-segment trust (e.g. self-employed applicants) is a
  natural next step.
- The risk model is deliberately simple and explainable; a gradient-boosted model with SHAP could
  replace it behind the same interface.

## Disclosure of tools

Built during the SNH'26 build phase (1-6 Dec 2026). Open-source libraries: scikit-learn, numpy,
pandas, pydantic, networkx, pyvis, streamlit, plotly, fastapi. Optional external API: Google
Gemini (plain-English summaries only). AI coding assistance (Claude) was used during
development; the design and every module are explained above.
