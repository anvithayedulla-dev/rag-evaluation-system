"""Hallucination rate analysis — per model, with sentence-level highlights."""

import json
import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
st.set_page_config(page_title="Hallucination Analysis", layout="wide")
st.title("🔍 Hallucination Detection")
st.caption("Sentence-level verification: which models fabricate facts, and how often.")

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

if "hallucination_score" not in df.columns or df["hallucination_score"].isna().all():
    st.info("No hallucination scores yet. Run the benchmark with the full experiment tracker.")
    st.stop()

df_h = df[df["hallucination_score"].notna()].copy()

# ── Hallucination rate per model ──────────────────────────────────────────────
st.subheader("Hallucination Rate by Model")
rate = df_h.groupby("model_used")["hallucination_score"].mean().reset_index()
rate.columns = ["Model", "Hallucination Rate"]
rate = rate.sort_values("Hallucination Rate", ascending=True)

fig = px.bar(rate, x="Hallucination Rate", y="Model", orientation="h",
             color="Hallucination Rate",
             color_continuous_scale=["green","yellow","red"],
             range_color=[0,1],
             labels={"Hallucination Rate":"Avg Hallucination Score (0=clean, 1=severe)"})
st.plotly_chart(fig, use_container_width=True)

# ── Verdict distribution ──────────────────────────────────────────────────────
if "hallucination_verdict" in df_h.columns:
    st.subheader("Verdict Distribution (Clean / Minor / Severe)")
    verdict_counts = df_h.groupby(["model_used","hallucination_verdict"]).size().reset_index(name="count")
    fig2 = px.bar(verdict_counts, x="model_used", y="count", color="hallucination_verdict",
                  barmode="stack",
                  color_discrete_map={"clean":"#28a745","minor":"#ffc107","severe":"#dc3545"})
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── Sentence-level highlight ──────────────────────────────────────────────────
st.subheader("Sentence-Level Analysis — Pick a Run")

has_sentences = df_h[df_h.get("hallucinated_sentences", pd.Series(dtype=str)).notna()] if "hallucinated_sentences" in df_h.columns else pd.DataFrame()

if has_sentences.empty:
    st.info("Sentence-level data will appear here after running the experiment tracker.")
else:
    sel_model = st.selectbox("Filter by model", ["All"] + sorted(df_h["model_used"].unique().tolist()))
    filtered = has_sentences if sel_model == "All" else has_sentences[has_sentences["model_used"] == sel_model]

    for _, row in filtered.head(5).iterrows():
        with st.expander(f"Q: {str(row.get('question',''))[:80]}  |  Model: {row.get('model_used','')}  |  Score: {row.get('hallucination_score',0):.2f}"):
            st.markdown(f"**Answer:** {row.get('answer','')}")
            st.markdown("---")
            try:
                sents = json.loads(row["hallucinated_sentences"])
                for s in sents:
                    if s["supported"]:
                        st.markdown(f"✅ <span style='color:green'>{s['sentence']}</span>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"🚨 <span style='color:red;font-weight:bold'>{s['sentence']}</span>", unsafe_allow_html=True)
                        st.markdown(f"<small style='color:gray'>Reason: {s.get('explanation','')}</small>", unsafe_allow_html=True)
            except:
                st.write(row.get("hallucinated_sentences",""))
