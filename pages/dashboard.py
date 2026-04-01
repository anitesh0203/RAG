import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
import json
from datetime import datetime
from eval.tracer import get_all_traces
from ingestion.loader import get_client

# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="RepoPolice — Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Observability Dashboard")
st.caption("Query traces, RAGAS scores, and system health")
st.divider()

# ── Sidebar — filter by repo ─────────────────────────────
with st.sidebar:
    st.header("Filter")

    try:
        client = get_client()
        collections = client.list_collections()
        collection_names = ["All"] + [col.name for col in collections]
    except Exception:
        collection_names = ["All"]

    selected = st.selectbox("Repo collection", options=collection_names)
    collection_filter = None if selected == "All" else selected

    if st.button("🔄 Refresh"):
        st.rerun()

# ── Load traces ──────────────────────────────────────────
traces = get_all_traces(collection_filter)

if not traces:
    st.info("No traces yet. Ask some questions in the Chat page first.")
    st.stop()

# ── Top metrics row ──────────────────────────────────────
st.subheader("Overview")

total_queries   = len(traces)
avg_latency     = sum(t["latency_ms"] for t in traces) / total_queries
avg_chunk_score = sum(t["avg_chunk_score"] for t in traces) / total_queries

# RAGAS scored traces
scored_traces   = [t for t in traces if t.get("ragas_scores")]
avg_faithfulness    = (
    sum(t["ragas_scores"]["faithfulness"] for t in scored_traces) / len(scored_traces)
    if scored_traces else None
)
avg_relevancy = (
    sum(t["ragas_scores"]["answer_relevancy"] for t in scored_traces) / len(scored_traces)
    if scored_traces else None
)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Total queries",
    total_queries,
)
col2.metric(
    "Avg latency",
    f"{avg_latency:.0f} ms",
)
col3.metric(
    "Avg retrieval score",
    f"{avg_chunk_score:.3f}",
)
col4.metric(
    "Avg faithfulness",
    f"{avg_faithfulness:.3f}" if avg_faithfulness else "N/A",
    help="Run eval/ragas_runner.py to populate"
)
col5.metric(
    "Avg answer relevancy",
    f"{avg_relevancy:.3f}" if avg_relevancy else "N/A",
    help="Run eval/ragas_runner.py to populate"
)

st.divider()

# ── Latency chart ────────────────────────────────────────
st.subheader("Latency over time")

import pandas as pd

df = pd.DataFrame([
    {
        "time":        t["timestamp"][:19].replace("T", " "),
        "latency_ms":  t["latency_ms"],
        "num_chunks":  t["num_chunks"],
        "avg_score":   t["avg_chunk_score"],
    }
    for t in traces
])

st.line_chart(df.set_index("time")["latency_ms"])

st.divider()

# ── RAGAS scores chart ───────────────────────────────────
if scored_traces:
    st.subheader("RAGAS scores over time")

    ragas_df = pd.DataFrame([
        {
            "time":              t["timestamp"][:19].replace("T", " "),
            "faithfulness":      t["ragas_scores"]["faithfulness"],
            "answer_relevancy":  t["ragas_scores"]["answer_relevancy"],
        }
        for t in scored_traces
    ])

    st.line_chart(ragas_df.set_index("time"))
else:
    st.info("No RAGAS scores yet — run `python -m eval.ragas_runner` to score traces.")

st.divider()

# ── Query history table ──────────────────────────────────
st.subheader("Query history")

for i, trace in enumerate(reversed(traces)):
    scores = trace.get("ragas_scores")

    # Header line
    col1, col2, col3 = st.columns([4, 1, 1])
    with col1:
        st.markdown(f"**{trace['question']}**")
    with col2:
        st.caption(f"⏱ {trace['latency_ms']:.0f}ms")
    with col3:
        st.caption(trace["timestamp"][:10])

    # Expandable detail
    with st.expander("View detail", expanded=False):

        # Answer
        st.markdown("**Answer**")
        st.markdown(trace["answer"])

        # RAGAS scores
        if scores:
            st.divider()
            st.markdown("**RAGAS scores**")
            s1, s2 = st.columns(2)
            s1.metric("Faithfulness",     scores["faithfulness"])
            s2.metric("Answer relevancy", scores["answer_relevancy"])
        else:
            st.caption("Not yet scored — run ragas_runner.py")

        # Sources
        if trace.get("sources"):
            st.divider()
            st.markdown("**Sources retrieved**")
            for src in trace["sources"]:
                st.markdown(
                    f"- `{src['name']}` — {src['file']} "
                    f"· score: **{src['score']}**"
                )

    st.divider()