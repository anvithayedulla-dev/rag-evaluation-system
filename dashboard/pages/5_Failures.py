"""Failure Intelligence — automatic failure diagnosis with explanations."""

import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
st.set_page_config(page_title="Failure Intelligence", layout="wide")
st.title("⚠️ Failure Intelligence")
st.caption("Automatic diagnosis of WHY each model failed — retrieval, context, hallucination, reasoning, or modality.")

FAILURE_COLORS = {
    "retrieval":      "#EF553B",
    "hallucination":  "#FF6692",
    "context":        "#FFA15A",
    "reasoning":      "#AB63FA",
    "modality":       "#19D3F3",
    "wrong_chunk_boundary": "#B6E880",
    "semantic_mismatch":    "#FF97FF",
    "none":           "#00CC96",
}

FAILURE_DESCRIPTIONS = {
    "retrieval":      "Relevant chunk never reached top-k — index or query issue.",
    "hallucination":  "Model invented facts not present in retrieved context.",
    "context":        "Chunk retrieved but answer needed more surrounding context.",
    "reasoning":      "Model had correct context but drew wrong conclusion.",
    "modality":       "Answer required reading a chart/image — text models cannot do this.",
    "wrong_chunk_boundary": "Answer split across chunk boundary — try semantic chunking.",
    "none":           "No failure — all scores above threshold.",
}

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

failure_col = "failure_category" if "failure_category" in df.columns else "failure_type"
if failure_col not in df.columns:
    st.warning("No failure data yet.")
    st.stop()

df[failure_col] = df[failure_col].fillna("none")

# ── Pie chart ─────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)
counts = df[failure_col].value_counts().reset_index()
counts.columns = ["Failure Type", "Count"]
fig_pie = px.pie(counts, names="Failure Type", values="Count",
                 color="Failure Type",
                 color_discrete_map=FAILURE_COLORS,
                 title="Overall Failure Distribution")
col1.plotly_chart(fig_pie, use_container_width=True)

# ── Failure rate per model ─────────────────────────────────────────────────────
fail_rate = df.groupby("model_used").apply(
    lambda x: (x[failure_col] != "none").sum() / len(x)
).reset_index()
fail_rate.columns = ["Model", "Failure Rate"]
fig_bar = px.bar(fail_rate.sort_values("Failure Rate", ascending=True),
                 x="Failure Rate", y="Model", orientation="h",
                 color="Failure Rate", color_continuous_scale=["green","red"],
                 title="Failure Rate by Model")
col2.plotly_chart(fig_bar, use_container_width=True)

# ── Failure type × model heatmap ──────────────────────────────────────────────
st.subheader("Failure Type × Model Heatmap")
pivot = df.groupby(["model_used", failure_col]).size().unstack(fill_value=0)
fig_heat = px.imshow(pivot, color_continuous_scale="Reds",
                     labels={"color":"Count"}, title="Which model fails in which way")
st.plotly_chart(fig_heat, use_container_width=True)

# ── Failure descriptions ───────────────────────────────────────────────────────
st.subheader("What Each Failure Type Means")
for ftype, desc in FAILURE_DESCRIPTIONS.items():
    color = FAILURE_COLORS.get(ftype, "#888")
    st.markdown(f"<span style='color:{color}'>●</span> **{ftype}** — {desc}", unsafe_allow_html=True)

st.divider()

# ── Sample failures table ──────────────────────────────────────────────────────
st.subheader("Sample Failures with Explanations")
failures = df[df[failure_col] != "none"].sort_values("groundedness_score" if "groundedness_score" in df else failure_col)
show = [c for c in ["question","model_used","chunking_strategy", failure_col,
                     "failure_explanation","groundedness_score","relevance_score"] if c in failures.columns]
st.dataframe(failures[show].head(20).reset_index(drop=True), use_container_width=True)
