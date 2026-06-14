"""Live query panel with per-sentence hallucination highlighting."""

import base64
import json
import os
import requests
import streamlit as st

API = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="Live Query", layout="wide")
st.title("🔍 Live Query")

ALL_MODELS = ["llama3-8b", "llama3-70b", "llama4-scout", "qwen3-32b", "compound", "gemini-flash"]
MODEL_LABELS = {
    "llama3-8b":    "Llama 3.1 8B — fast",
    "llama3-70b":   "Llama 3.3 70B — strong reasoning",
    "llama4-scout": "Llama 4 Scout 17B — latest Meta",
    "qwen3-32b":    "Qwen3 32B — structured data",
    "compound":     "Compound Mini — agentic",
    "gemini-flash": "Gemini 2.5 Flash — multimodal ★",
}

with st.form("query"):
    question  = st.text_input("Question", placeholder="Ask anything about your uploaded documents")
    mode      = st.radio("Mode", ["Compare ALL models", "Single model"], horizontal=True)
    col1, col2, col3 = st.columns(3)
    model     = col1.selectbox("Model (single)", ALL_MODELS, format_func=lambda k: MODEL_LABELS[k])
    strategy  = col2.selectbox("Chunking strategy", ["fixed", "overlap", "recursive", "semantic", "sliding_window", "section_aware"])
    parsing   = col3.selectbox("Parsing mode", ["multimodal", "basic"])
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question:
    models_to_run = ALL_MODELS if mode == "Compare ALL models" else [model]
    results, errors = {}, {}

    prog = st.progress(0)
    for i, m in enumerate(models_to_run):
        prog.progress((i + 1) / len(models_to_run), text=f"Querying {MODEL_LABELS[m]}...")
        try:
            r = requests.post(f"{API}/query",
                json={"question": question, "model": m, "strategy": strategy, "parsing_mode": parsing},
                timeout=90)
            r.raise_for_status()
            results[m] = r.json()
        except Exception as e:
            errors[m] = str(e)
    prog.empty()

    st.subheader("Model Comparison" if len(models_to_run) > 1 else f"Answer — {MODEL_LABELS[models_to_run[0]]}")
    st.caption(f"Question: **{question}** | Strategy: `{strategy}` | Parsing: `{parsing}`")

    cols = st.columns(len(models_to_run))
    for col, m in zip(cols, models_to_run):
        is_best = (m == "gemini-flash" and parsing == "multimodal") or \
                  (len(models_to_run) == 1)
        col.markdown(f"### {'✅ ' if is_best else ''}{MODEL_LABELS[m]}")
        if is_best:
            col.success("BEST FOR THIS DOC TYPE")
        if m in results:
            col.markdown(results[m].get("answer", ""))
        else:
            col.error(errors.get(m, "failed"))

    # Hallucination highlight for single-model mode
    if len(models_to_run) == 1 and model in results:
        data = results[model]
        hall_sentences = json.loads(data.get("hallucinated_sentences") or "[]")
        if hall_sentences:
            st.subheader("🔬 Hallucination Analysis")
            for s in hall_sentences:
                color = "#d4edda" if s["supported"] else "#f8d7da"
                icon  = "✅" if s["supported"] else "⚠️"
                st.markdown(
                    f"<div style='background:{color};padding:8px 12px;border-radius:4px;"
                    f"margin:4px 0;font-size:0.9em'>{icon} {s['sentence']}"
                    + (f"<br><small style='color:#666'>{s['explanation']}</small>" if not s["supported"] else "")
                    + "</div>",
                    unsafe_allow_html=True,
                )
