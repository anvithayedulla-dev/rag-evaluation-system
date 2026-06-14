"""Chunking strategy benchmarks — recall, precision, latency, quality."""

import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
st.set_page_config(page_title="Chunking Benchmarks", layout="wide")
st.title("✂️ Chunking Strategy Benchmarks")
st.caption("How different chunking strategies affect retrieval quality and answer accuracy.")

@st.cache_data(ttl=15)
def load():
    try:
        r = requests.get(f"{API_BASE}/results?limit=2000", timeout=10)
        r.raise_for_status()
        data = r.json()
        return pd.DataFrame(data["rows"]) if data.get("rows") else pd.DataFrame()
    except:
        return pd.DataFrame()

df = load()
if df.empty:
    st.warning("No data yet. Run Auto-Evaluation first.")
    st.stop()

STRATEGY_COLORS = {
    "fixed":          "#636EFA",
    "overlap":        "#EF553B",
    "semantic":       "#00CC96",
    "recursive":      "#AB63FA",
    "sliding_window": "#FFA15A",
    "section_aware":  "#19D3F3",
}

strategies = sorted(df["chunking_strategy"].unique())

# ── RAGAS scores by strategy ──────────────────────────────────────────────────
st.subheader("RAGAS Scores by Chunking Strategy")

score_agg = (
    df.groupby("chunking_strategy")[["groundedness_score","relevance_score","recall_score"]]
    .mean().reset_index()
    .melt(id_vars="chunking_strategy", var_name="metric", value_name="score")
)
score_agg["metric"] = score_agg["metric"].map({
    "groundedness_score": "Faithfulness",
    "relevance_score":    "Answer Relevancy",
    "recall_score":       "Context Recall",
})
fig = px.bar(score_agg, x="chunking_strategy", y="score", color="metric",
             barmode="group", range_y=[0,1],
             color_discrete_sequence=px.colors.qualitative.Set2,
             labels={"chunking_strategy":"Strategy","score":"Score"})
st.plotly_chart(fig, use_container_width=True)

# ── Retrieval metrics ──────────────────────────────────────────────────────────
ret_cols = [c for c in ["retrieval_precision","retrieval_recall","retrieval_mrr","retrieval_ndcg"] if c in df.columns and df[c].notna().any()]
if ret_cols:
    st.subheader("Retrieval Metrics by Strategy (Precision, Recall, MRR, NDCG)")
    ret_agg = df.groupby("chunking_strategy")[ret_cols].mean().reset_index()
    ret_melt = ret_agg.melt(id_vars="chunking_strategy", var_name="metric", value_name="score")
    fig2 = px.bar(ret_melt, x="chunking_strategy", y="score", color="metric",
                  barmode="group", range_y=[0,1],
                  labels={"chunking_strategy":"Strategy","score":"Score"})
    st.plotly_chart(fig2, use_container_width=True)

# ── Latency ───────────────────────────────────────────────────────────────────
if "retrieval_latency_ms" in df.columns and df["retrieval_latency_ms"].notna().any():
    st.subheader("⏱ Retrieval Latency by Strategy")
    lat = df.groupby("chunking_strategy")["retrieval_latency_ms"].mean().reset_index()
    fig3 = px.bar(lat, x="chunking_strategy", y="retrieval_latency_ms",
                  color="chunking_strategy",
                  color_discrete_map=STRATEGY_COLORS,
                  labels={"chunking_strategy":"Strategy","retrieval_latency_ms":"Avg Latency (ms)"})
    st.plotly_chart(fig3, use_container_width=True)

# ── Winner table ──────────────────────────────────────────────────────────────
st.subheader("🏆 Strategy Leaderboard")
agg = df.groupby("chunking_strategy")[["groundedness_score","relevance_score","recall_score"]].mean()
agg["avg_score"] = agg.mean(axis=1)
agg = agg.sort_values("avg_score", ascending=False).reset_index()
st.dataframe(agg.style.highlight_max(subset=["avg_score"], color="#d4edda"), use_container_width=True)
st.success(f"🥇 Best strategy: **{agg.iloc[0]['chunking_strategy']}** with avg RAGAS score {agg.iloc[0]['avg_score']:.3f}")
