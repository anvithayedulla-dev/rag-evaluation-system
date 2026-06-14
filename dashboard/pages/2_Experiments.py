"""Experiment history — every run logged with all metrics."""

import json
import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
st.set_page_config(page_title="Experiments", layout="wide")
st.title("📋 Experiment History")

@st.cache_data(ttl=15)
def load():
    try:
        r = requests.get(f"{API_BASE}/results?limit=2000", timeout=10)
        r.raise_for_status()
        data = r.json()
        return pd.DataFrame(data["rows"]) if data.get("rows") else pd.DataFrame()
    except Exception as e:
        st.error(f"Cannot connect to API: {e}")
        return pd.DataFrame()

df = load()
if df.empty:
    st.warning("No experiments yet. Upload a PDF and click Run Auto-Evaluation.")
    st.stop()

# Filters
with st.sidebar:
    st.header("Filters")
    models = st.multiselect("Model", sorted(df["model_used"].unique()), default=list(df["model_used"].unique()))
    strategies = st.multiselect("Chunking", sorted(df["chunking_strategy"].unique()), default=list(df["chunking_strategy"].unique()))

df = df[df["model_used"].isin(models) & df["chunking_strategy"].isin(strategies)]

# Summary metrics
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total runs", len(df))
c2.metric("Avg faithfulness", f"{df['groundedness_score'].mean():.3f}" if "groundedness_score" in df else "N/A")
c3.metric("Avg relevancy", f"{df['relevance_score'].mean():.3f}" if "relevance_score" in df else "N/A")
c4.metric("Avg recall", f"{df['recall_score'].mean():.3f}" if "recall_score" in df else "N/A")
hall_col = "hallucination_score"
c5.metric("Avg hallucination", f"{df[hall_col].mean():.3f}" if hall_col in df.columns else "N/A")

st.divider()

# Latency comparison
if "generation_latency_ms" in df.columns and df["generation_latency_ms"].notna().any():
    st.subheader("⏱ Generation Latency by Model")
    lat = df.groupby("model_used")["generation_latency_ms"].mean().reset_index()
    lat.columns = ["Model", "Avg Latency (ms)"]
    fig = px.bar(lat, x="Model", y="Avg Latency (ms)", color="Model",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("All Experiment Runs")

show_cols = [c for c in [
    "question", "model_used", "chunking_strategy", "doc_type",
    "groundedness_score", "relevance_score", "recall_score",
    "hallucination_score", "hallucination_verdict",
    "retrieval_latency_ms", "generation_latency_ms",
    "failure_type", "failure_explanation",
] if c in df.columns]

st.dataframe(df[show_cols].reset_index(drop=True), use_container_width=True, height=500)

# Drill-down
if st.checkbox("Show hallucinated sentences for selected run"):
    run_idx = st.number_input("Row index", min_value=0, max_value=len(df)-1, value=0)
    row = df.iloc[run_idx]
    if "hallucinated_sentences" in df.columns and pd.notna(row.get("hallucinated_sentences")):
        try:
            sents = json.loads(row["hallucinated_sentences"])
            st.markdown(f"**Answer:** {row.get('answer','')}")
            st.markdown("**Sentence-level verdict:**")
            for s in sents:
                color = "green" if s["supported"] else "red"
                icon  = "✅" if s["supported"] else "🚨"
                st.markdown(
                    f"<span style='color:{color}'>{icon} {s['sentence']}</span><br>"
                    f"<small>{s.get('explanation','')}</small>",
                    unsafe_allow_html=True,
                )
        except Exception:
            st.info("No sentence-level data for this run.")
