"""Evidence graph: sources -> facts -> fields -> decision, with conflict edges."""

from __future__ import annotations

import networkx as nx

from .schema import DecisionTrace

SOURCE_COLOR = {
    "applicant_form": "#E8A33D",
    "bank_statement": "#3D8BE8",
    "credit_bureau": "#8B5CF6",
}
DECISION_COLOR = {"approve": "#16A34A", "reject": "#DC2626", "human_review": "#F59E0B"}


def build_graph(trace: DecisionTrace) -> nx.DiGraph:
    g = nx.DiGraph()
    dec = trace.decision.value if trace.decision else "pending"
    g.add_node("decision", label=f"DECISION\n{dec.upper()}", kind="decision",
               color=DECISION_COLOR.get(dec, "#9CA3AF"), size=34)

    stale_ids = {s.evidence_id for s in trace.stale}
    conflict_ids = {i for c in trace.conflicts for i in c.evidence_ids}

    for e in trace.evidence:
        src_node = f"src:{e.source_record_id}"
        if src_node not in g:
            g.add_node(src_node, label=f"{e.source.value}\n{e.source_record_id}", kind="source",
                       color=SOURCE_COLOR[e.source.value], size=26,
                       title=f"observed {e.observed_at.date()} | trust {e.source_reliability:.2f}")
        field_node = f"field:{e.field}"
        if field_node not in g:
            g.add_node(field_node, label=e.field, kind="field", color="#64748B", size=18)
        val = f"{e.value:,.0f}" if isinstance(e.value, (int, float)) and abs(e.value) >= 100 else e.value
        flags = (" ⚠ conflict" if e.evidence_id in conflict_ids else "") + \
                (" ⏳ stale" if e.evidence_id in stale_ids else "")
        g.add_node(e.evidence_id, label=f"{val}{flags}", kind="fact",
                   color="#FCA5A5" if flags else "#E5E7EB", size=14,
                   title=f"{e.evidence_id}\ntrust {e.source_reliability:.2f}")
        g.add_edge(src_node, e.evidence_id, rel="reports")
        g.add_edge(e.evidence_id, field_node, rel="supports", width=1 + 3 * e.source_reliability)

    for c in trace.conflicts:
        a, b = c.evidence_ids
        g.add_edge(a, b, rel="conflicts", color="#DC2626", width=3,
                   title=f"{c.field}: {c.relative_gap:.0%} gap ({c.severity.value})")

    for m in trace.missing:
        node = f"missing:{m.expected_source.value}"
        if node not in g:
            g.add_node(node, label=f"MISSING\n{m.expected_source.value}", kind="missing",
                       color="#FFFFFF", size=22, title=m.reason)
        g.add_edge(node, f"field:{m.field}", rel="missing", color="#9CA3AF", dashes=True)

    for n, d in list(g.nodes(data=True)):
        if d.get("kind") == "field":
            g.add_edge(n, "decision", rel="feeds")
    return g


def to_pyvis_html(g: nx.DiGraph, height: str = "560px") -> str:
    from pyvis.network import Network

    net = Network(height=height, width="100%", directed=True, bgcolor="#FFFFFF", font_color="#111827",
                  cdn_resources="in_line")
    for n, d in g.nodes(data=True):
        net.add_node(n, label=d.get("label", n), color=d.get("color"), size=d.get("size", 12),
                     title=d.get("title", d.get("label", n)),
                     shape="box" if d.get("kind") in ("decision", "source", "missing") else "dot")
    for u, v, d in g.edges(data=True):
        net.add_edge(u, v, title=d.get("title", d.get("rel", "")), color=d.get("color", "#CBD5E1"),
                     width=d.get("width", 1), dashes=d.get("dashes", False),
                     arrows="" if d.get("rel") == "conflicts" else "to")
    net.set_options("""{"nodes": {"font": {"size": 15}}, "physics": {"solver": "forceAtlas2Based",
      "forceAtlas2Based": {"gravitationalConstant": -60, "springLength": 110},
      "stabilization": {"iterations": 200}}, "edges": {"smooth": {"type": "dynamic"}}}""")
    return net.generate_html()
