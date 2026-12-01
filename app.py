"""TrustChain AI - Streamlit demo.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trustchain import llm, service
from trustchain.engine import T_APPROVE, T_REJECT
from trustchain.feedback import apply_outcome
from trustchain.graph import build_graph, to_pyvis_html

st.set_page_config(page_title="TrustChain AI", page_icon="🔗", layout="wide")

DECISION_STYLE = {
    "approve": ("✅ APPROVE", "#16A34A"),
    "reject": ("⛔ REJECT", "#DC2626"),
    "human_review": ("🧑‍⚖️ HUMAN REVIEW", "#D97706"),
}
SOURCE_LABEL = {"applicant_form": "Applicant form", "bank_statement": "Bank statement",
                "credit_bureau": "Credit bureau"}


@st.cache_resource(show_spinner="Preparing data, training the risk model, replaying the stream…")
def boot():
    service.ensure_data()
    return service.demo_cases()


cases = boot()

st.title("🔗 TrustChain AI")
st.caption("A self-auditing decision engine: every decision comes with its evidence, provenance, "
           "conflicts, uncertainty, policy checks, and a feedback loop that learns which sources to trust.")

tab_decide, tab_learn, tab_audit, tab_about = st.tabs(
    ["Decide & audit", "Feedback loop", "Audit log", "How it works"])

# ---------------------------------------------------------------------------
with tab_decide:
    left, right = st.columns([1, 2])
    with left:
        choice = st.selectbox("Demo application", list(cases) + ["Pick any application ID…"])
        if choice == "Pick any application ID…":
            ids = list(service.applications())[service.N_HISTORY:]
            app_id = st.selectbox("Application", ids)
        else:
            app_id = cases[choice]
        learned = st.toggle("Use learned source trust (after feedback)", value=True,
                            help="Off = every source trusted equally (0.5), as on day one.")
        app = service.applications()[app_id]
        with st.expander("Raw source documents"):
            st.json(app["sources"])

    eng = service.engine(learned)
    trace = eng.decide(app)
    u = trace.uncertainty
    label, color = DECISION_STYLE[trace.decision.value]

    with right:
        st.markdown(
            f"<div style='padding:14px 18px;border-radius:10px;background:{color}15;"
            f"border:2px solid {color}'><span style='font-size:26px;font-weight:700;color:{color}'>"
            f"{label}</span><span style='float:right;color:#555'>{trace.application_id} · "
            f"{trace.trace_id}</span></div>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("P(default)", f"{u.model_probability:.1%}")
        c2.metric("Evidence quality", f"{u.evidence_quality:.0%}")
        c3.metric("Decision confidence", f"{u.final_confidence:.0%}")
        c4.metric("Conflicts", len(trace.conflicts))

        st.subheader("Reasoning")
        for r in trace.reasoning:
            st.markdown(f"**{r.step}.** {r.statement}")

        if llm.available():
            if st.button("Explain in plain English (Gemini)"):
                with st.spinner("Asking Gemini to summarise the trace…"):
                    try:
                        st.info(llm.explain(trace))
                    except Exception as ex:  # network/key problems shouldn't break the demo
                        st.warning(f"LLM summary unavailable: {ex}")

    st.subheader("Evidence graph")
    st.caption("Boxes are source documents; dots are facts; red links are conflicts; edge width = learned trust.")
    st.iframe(to_pyvis_html(build_graph(trace)), height=580)

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Policy checks")
        st.dataframe(pd.DataFrame([{
            "rule": c.rule_id, "description": c.description,
            "result": "✅ pass" if c.passed else ("❌ fail" if c.passed is False else "❔ unknown"),
            "detail": c.detail} for c in trace.policy_checks]), hide_index=True, width="stretch")
        st.subheader("Uncertainty notes")
        for n in u.notes:
            if not n.startswith("resolved="):
                st.markdown(f"- {n}")
    with g2:
        st.subheader("Evidence & provenance")
        st.dataframe(pd.DataFrame([{
            "field": e.field, "value": e.value, "source": SOURCE_LABEL[e.source.value],
            "record": e.source_record_id, "observed": e.observed_at.date().isoformat(),
            "trust": round(e.source_reliability, 2)} for e in trace.evidence]),
            hide_index=True, width="stretch")

    st.subheader("What actually happened?")
    real = service.outcomes()[app_id]
    o1, o2 = st.columns([1, 2])
    with o1:
        if st.button("Reveal outcome & run feedback"):
            res = apply_outcome(service.engine(learned), app, trace, bool(real))
            st.session_state["fb"] = res
    if "fb" in st.session_state and st.session_state["fb"].trace.application_id == app_id:
        res = st.session_state["fb"]
        o = res.trace.outcome
        with o2:
            st.markdown(f"**Outcome:** {'defaulted' if o.defaulted else 'repaid'} · "
                        f"**decision was** "
                        f"{'—' if o.decision_was_correct is None else ('correct ✅' if o.decision_was_correct else 'wrong ❌')}")
            if o.attributed_sources:
                st.markdown("**Error attributed to:** " + ", ".join(f"`{s}`" for s in o.attributed_sources))
            if res.updates:
                st.markdown("**Trust updates:**")
                st.dataframe(pd.DataFrame(res.updates), hide_index=True)
    st.download_button("Download machine-readable trace (JSON)", trace.model_dump_json(indent=2),
                       file_name=f"{trace.trace_id}.json", mime="application/json")

# ---------------------------------------------------------------------------
with tab_learn:
    rep = service.report()
    st.markdown(f"The engine decided **{rep['config']['n_stream']}** new applications in batches of "
                f"{rep['config']['batch']}. After each batch, real outcomes arrived and the feedback "
                f"loop updated how much it trusts each source. A **static** copy never learned.")

    st.subheader("Learned trust per source")
    hist = pd.DataFrame(rep["reliability_history"]).set_index("step")
    keep = [c for c in hist.columns if c.split("|")[1] in ("monthly_income", "existing_emi")]
    fig = go.Figure()
    for c in keep:
        src, fld = c.split("|")
        fig.add_trace(go.Scatter(x=hist.index, y=hist[c], mode="lines+markers",
                                 name=f"{SOURCE_LABEL[src]} · {fld}"))
    fig.add_hline(y=0.5, line_dash="dot", line_color="#999")
    fig.update_layout(height=360, xaxis_title="batch", yaxis_title="trust (Beta mean)",
                      yaxis_range=[0, 1], margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Nobody told the system which source lies. It learned from outcomes that the "
               "applicant form overstates income and that old bureau reports miss recent loans.")

    st.subheader("Static vs learning, on applications with conflicting evidence")
    rows = []
    for k, nice in [("brier", "Brier score ↓"), ("logloss", "Log-loss ↓"), ("ece", "Calibration error (ECE) ↓"),
                    ("human_review_rate", "Sent to human review ↓"), ("mean_p", "Mean predicted P(default)"),
                    ("default_rate", "Actual default rate")]:
        s, l = rep["conflicted"]["static"][k], rep["conflicted"]["learning"][k]
        rows.append({"metric": nice, "static": s, "learning": l,
                     "change": f"{(l - s) / s:+.0%}" if s else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    df = pd.read_csv(service.DATA / "stream_results.csv")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Reliability diagram (conflicted cases)**")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#999"),
                                 name="perfect"))
        for eng_name in ("static", "learning"):
            d = df[(df.engine == eng_name) & df.conflicted].copy()
            d["bin"] = pd.cut(d.p, np.linspace(0, 1, 8))
            b = d.groupby("bin", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
            b = b[b.n >= 5]
            fig.add_trace(go.Scatter(x=b.p, y=b.y, mode="lines+markers", name=eng_name))
        fig.update_layout(height=340, xaxis_title="predicted P(default)", yaxis_title="observed default rate",
                          margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Brier score per batch (conflicted cases)**")
        pb = pd.DataFrame(rep["per_batch"])
        fig = go.Figure()
        fig.add_trace(go.Bar(x=pb.batch, y=pb.static_brier, name="static"))
        fig.add_trace(go.Bar(x=pb.batch, y=pb.learning_brier, name="learning"))
        fig.update_layout(height=340, barmode="group", xaxis_title="batch", yaxis_title="Brier ↓",
                          margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

    with st.expander("All applications (not just conflicted)"):
        st.dataframe(pd.DataFrame(rep["overall"]).T, width="stretch")

# ---------------------------------------------------------------------------
with tab_audit:
    st.markdown("Every decision made by the learning engine during the stream, with its outcome.")
    rows = service.store().query(
        "SELECT trace_id, application_id, batch, decision, p_default, evidence_quality, confidence, "
        "n_conflicts, defaulted, correct FROM traces ORDER BY batch, application_id")
    log = pd.DataFrame(rows, columns=["trace_id", "application_id", "batch", "decision", "p_default",
                                      "evidence_quality", "confidence", "conflicts", "defaulted", "correct"])
    f1, f2, f3 = st.columns(3)
    dec_f = f1.multiselect("Decision", ["approve", "reject", "human_review"],
                           default=["approve", "reject", "human_review"])
    only_conf = f2.checkbox("Only with conflicts")
    only_wrong = f3.checkbox("Only wrong decisions")
    view = log[log.decision.isin(dec_f)]
    if only_conf:
        view = view[view.conflicts > 0]
    if only_wrong:
        view = view[view.correct == 0]
    st.dataframe(view, hide_index=True, width="stretch", height=320)

    tid = st.selectbox("Open a trace", view.trace_id.tolist()[:500] or ["—"])
    if tid and tid != "—":
        t = service.store().get(tid)
        if t and t.outcome and t.outcome.attributed_sources:
            st.error("Error attributed to: " + ", ".join(t.outcome.attributed_sources))
        st.json(json.loads(t.model_dump_json()) if t else {})

    wrong = log[log.correct == 0]
    if len(wrong):
        st.subheader("Error attribution summary")
        blame: dict[str, int] = {}
        for tid in wrong.trace_id:
            t = service.store().get(tid)
            for s in (t.outcome.attributed_sources if t and t.outcome else []):
                blame[s] = blame.get(s, 0) + 1
        st.bar_chart(pd.Series(blame).sort_values(ascending=False))

# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(f"""
**Pipeline for one decision**

1. **Evidence extraction** - every fact is tagged with its source document, record ID, date and current trust.
2. **Conflict / gap / staleness detection** - sources reporting the same field are cross-checked.
3. **Field resolution** - conflicting values are combined, weighted by learned trust (stale facts count less).
4. **Risk model** - logistic regression gives P(default) and per-feature contributions.
5. **Sensitivity** - P(default) recomputed believing each conflicting source alone.
6. **Policy checks** - hard rules (reject) and verification rules (human review).
7. **Confidence** - evidence quality (penalised by conflicts that we cannot yet resolve, missing and stale data) x model margin.
8. **Decision** - approve below {T_APPROVE:.0%}, reject at/above {T_REJECT:.0%}, otherwise or when the answer flips with low quality, a human reviews.
9. **Feedback** - when the outcome arrives, each conflicting source's version is scored against reality (log-loss) and the winner's Beta trust goes up.
10. **Error attribution** - for wrong decisions, the source whose value led us astray is named.

Data is simulated (see `trustchain/data/simulate.py`) so that the ground truth of which source is lying is known and the system can be evaluated honestly. The engine never sees that ground truth.
""")
