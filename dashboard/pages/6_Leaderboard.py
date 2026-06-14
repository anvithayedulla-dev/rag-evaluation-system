"""Model × Document Type leaderboard."""

import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
st.set_page_config(page_title="Leaderboard", layout="wide")
st.title("🏆 Model Leaderboard")
st.caption("Best model per document type, metric, and chunking strategy.")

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

score_cols = {
    "Faithfulness": "groundedness_score",
    "Answer Relevancy": "relevance_score",
    "Context Recall": "recall_score",
}

metric = st.selectbox("Metric", list(score_cols.keys()))
col = score_cols[metric]

if col not in df.columns:
    st.warning(f"No {metric} data yet.")
    st.stop()

# ── Model × Doc Type pivot ─────────────────────────────────────────────────────
st.subheader(f"{metric} — Model × Document Type")
pivot = df.groupby(["model_used","doc_type"])[col].mean().unstack(fill_value=0)
fig = px.imshow(pivot, color_continuous_scale="RdYlGn", range_color=[0,1],
                labels={"color": metric}, title=f"{metric} by Model and Document Type")
st.plotly_chart(fig, use_container_width=True)

# ── Best model per doc type ───────────────────────────────────────────────────
st.subheader(f"Best Model per Document Type ({metric})")
best = df.groupby(["doc_type","model_used"])[col].mean().reset_index()
best_per_type = best.loc[best.groupby("doc_type")[col].idxmax()]
for _, row in best_per_type.iterrows():
    st.success(f"**{row['doc_type']}** → {row['model_used']} ({row[col]:.3f})")

st.divider()

# ── Overall ranking ────────────────────────────────────────────────────────────
st.subheader("Overall Model Ranking")
overall = df.groupby("model_used")[list(score_cols.values())].mean()
overall.columns = list(score_cols.keys())
overall["Avg Score"] = overall.mean(axis=1)
overall = overall.sort_values("Avg Score", ascending=False)

if "hallucination_score" in df.columns:
    hall = df.groupby("model_used")["hallucination_score"].mean()
    overall["Hallucination Rate"] = hall

st.dataframe(
    overall.style.highlight_max(subset=["Avg Score"], color="#d4edda")
                 .highlight_min(subset=["Hallucination Rate"] if "Hallucination Rate" in overall else [], color="#d4edda")
                 .format("{:.3f}"),
    use_container_width=True,
)

# ── Chunking × model ──────────────────────────────────────────────────────────
st.subheader(f"{metric} — Chunking Strategy × Model")
pivot2 = df.groupby(["chunking_strategy","model_used"])[col].mean().unstack(fill_value=0)
fig2 = px.imshow(pivot2, color_continuous_scale="Blues", range_color=[0,1],
                 labels={"color": metric})
st.plotly_chart(fig2, use_container_width=True)
