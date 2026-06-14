"""
Streamlit dashboard for RAG evaluation results.

Sections:
1. Summary metrics — best combination highlighted
2. RAGAS scores by model / strategy / doc type (grouped bar charts)
3. Basic vs multimodal parsing comparison
4. Failure breakdown pie chart
5. Sample failures table with drill-down
"""

import json
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(
    page_title="RAG Evaluation System",
    page_icon="🔍",
    layout="wide",
)

# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=30)
def load_results() -> pd.DataFrame:
    try:
        resp = requests.get(f"{API_BASE}/results?limit=2000", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not data["rows"]:
            return pd.DataFrame()
        return pd.DataFrame(data["rows"])
    except Exception as e:
        st.error(f"Cannot connect to API at {API_BASE}: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=30)
def load_failures() -> dict:
    try:
        resp = requests.get(f"{API_BASE}/failures", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


@st.cache_data(ttl=30)
def load_findings() -> dict:
    try:
        resp = requests.get(f"{API_BASE}/findings", timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {"findings": [], "insights_table": [], "retrieval_quality": []}


# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("🔍 RAG Evaluation")
st.sidebar.markdown("**Filters**")

st.title("RAG Evaluation & Failure Intelligence Dashboard")

# ── Upload PDF (shown at top always) ─────────────────────────────────────────

st.header("📂 Upload a PDF")

LANGUAGE_OPTIONS = {
    "English":    "minilm",
    "Multilingual (French, Hindi, Arabic, Chinese, Spanish, etc.)": "multilingual-e5",
}

uploaded_file = st.file_uploader("Click to browse and upload any PDF", type=["pdf"])
upload_col1, upload_col2, upload_col3 = st.columns([2, 2, 1])
upload_doc_type = upload_col1.text_input("Label (optional)", value="", placeholder="e.g. resume, report, invoice")
upload_parsing = upload_col2.selectbox("Parsing mode", ["multimodal", "basic"])

lang_col, btn_col = st.columns([3, 1])
upload_language = lang_col.selectbox(
    "Document language",
    list(LANGUAGE_OPTIONS.keys()),
    help="For non-English PDFs, select Multilingual — it uses a model trained on 100+ languages so retrieval works correctly.",
)
upload_embedder = LANGUAGE_OPTIONS[upload_language]

if btn_col.button("Upload & Index", type="primary"):
    if uploaded_file:
        with st.spinner(f"Indexing {uploaded_file.name} with {'multilingual' if 'multilingual' in upload_embedder else 'English'} embeddings..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/ingest",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                    data={
                        "doc_type": upload_doc_type.strip() or "general",
                        "parsing_mode": upload_parsing,
                        "embedding_model": upload_embedder,
                    },
                    timeout=900,
                )
                resp.raise_for_status()
                result = resp.json()
                st.success(f"Done! {result['chunks_added']} chunks indexed from {result['filename']}.")
                if upload_embedder == "multilingual-e5":
                    st.info("Multilingual index built — you can now ask questions in any language, including the document's original language.")
            except Exception as e:
                st.error(f"Upload failed: {e}")
    else:
        st.warning("Please select a PDF file first.")

st.divider()

# ── Auto Evaluate ─────────────────────────────────────────────────────────────

st.header("⚡ Auto-Evaluate")
st.caption("Automatically generates questions from your already-indexed document and runs all 6 models — no need to re-upload. Just make sure you've clicked Upload & Index at least once.")

ae_col1, ae_col2, ae_col3 = st.columns([2, 1, 1])
ae_doc_type = ae_col1.text_input("Document label (tag for grouping results)", value="general", key="ae_doc_type",
    help="This is just a tag for grouping results. Leave as 'general' if you didn't set a label when uploading.")
ae_n = ae_col2.number_input("Questions to generate", min_value=3, max_value=15, value=5)
ae_parsing = ae_col3.selectbox("Parsing mode", ["multimodal", "basic"], key="ae_parsing")

if st.button("🚀 Run Auto-Evaluation", type="primary"):
    with st.spinner("Generating questions from your document and running all models... (2-5 min)"):
        try:
            resp = requests.post(
                f"{API_BASE}/auto-evaluate",
                params={"doc_type": ae_doc_type, "parsing_mode": ae_parsing, "n_questions": int(ae_n)},
                timeout=600,
            )
            resp.raise_for_status()
            result = resp.json()
            st.success(
                f"Done! Generated **{result['questions_generated']} questions**, "
                f"logged **{result['experiments_logged']} experiments**."
            )

            qs = result.get("questions", [])
            text_qs  = [q for q in qs if not isinstance(q, dict) or q.get("source") != "visual"]
            visual_qs = [q for q in qs if isinstance(q, dict) and q.get("source") == "visual"]

            with st.expander(f"Questions that were run ({len(qs)} total)", expanded=True):
                if text_qs:
                    st.markdown("**📄 Text questions:**")
                    for i, item in enumerate(text_qs, 1):
                        q = item["question"] if isinstance(item, dict) else item
                        st.markdown(f"{i}. {q}")
                if visual_qs:
                    st.markdown("**🖼️ Chart / diagram questions (Gemini):**")
                    for i, item in enumerate(visual_qs, 1):
                        q = item["question"] if isinstance(item, dict) else item
                        st.markdown(f"{i}. {q}")

            load_results.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Auto-evaluation failed: {e}")

st.divider()

df_full = load_results()

if df_full.empty:
    st.warning("No results yet. Upload a PDF above and ask questions.")
    st.stop()

# Sidebar filters
models_available = sorted(df_full["model_used"].unique())
strategies_available = sorted(df_full["chunking_strategy"].unique())
doc_types_available = sorted(df_full["doc_type"].unique())

sel_models = st.sidebar.multiselect("Models", models_available, default=models_available)
sel_strategies = st.sidebar.multiselect("Chunking strategy", strategies_available, default=strategies_available)
sel_doc_types = st.sidebar.multiselect("Doc type", doc_types_available, default=doc_types_available)

df = df_full[
    df_full["model_used"].isin(sel_models) &
    df_full["chunking_strategy"].isin(sel_strategies) &
    df_full["doc_type"].isin(sel_doc_types)
].drop_duplicates(subset=["query", "model_used"])

# ── 0. Key Findings ───────────────────────────────────────────────────────────

st.header("🔬 Key Findings")
findings_data = load_findings()
findings_list = findings_data.get("findings", [])
if findings_list:
    for i, f_txt in enumerate(findings_list, 1):
        st.markdown(f"**{i}.** {f_txt}")
else:
    st.info("Run Auto-Evaluation to generate findings automatically from your experiment data.")

st.divider()

# ── 1. Summary cards ──────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total experiments", len(df))
col2.metric("Avg faithfulness", f"{df['groundedness_score'].mean():.3f}")
col3.metric("Avg answer relevancy", f"{df['relevance_score'].mean():.3f}")
col4.metric("Avg context recall", f"{df['recall_score'].mean():.3f}")

# Best combination
agg = (
    df.groupby(["model_used", "chunking_strategy", "doc_type"])[
        ["groundedness_score", "relevance_score", "recall_score"]
    ]
    .mean()
    .assign(avg_score=lambda x: x.mean(axis=1))
    .reset_index()
    .sort_values("avg_score", ascending=False)
)

if not agg.empty:
    best = agg.iloc[0]
    st.success(
        f"🏆 **Best combination:** {best['model_used']} × {best['chunking_strategy']} "
        f"× {best['doc_type']} — avg RAGAS score {best['avg_score']:.3f}"
    )

# ── Data quality warning ──────────────────────────────────────────────────────

MIN_EXPERIMENTS = 15
if "chunking_strategy" in df.columns:
    strategy_counts = df.groupby("chunking_strategy").size()
    thin_strategies = [s for s, n in strategy_counts.items() if n < MIN_EXPERIMENTS]
    if thin_strategies:
        st.warning(
            f"⚠️ **Insufficient data for reliable comparison:** "
            f"Strategies {thin_strategies} have fewer than {MIN_EXPERIMENTS} experiments. "
            f"Current counts: {strategy_counts.to_dict()}. "
            "Run Auto-Evaluation again to collect more data."
        )

# ── 2. RAGAS scores by model ──────────────────────────────────────────────────

st.header("RAGAS Scores by Model")

model_agg = (
    df.groupby("model_used")[["groundedness_score", "relevance_score", "recall_score"]]
    .mean()
    .reset_index()
    .melt(id_vars="model_used", var_name="metric", value_name="score")
)
model_agg["metric"] = model_agg["metric"].map({
    "groundedness_score": "Faithfulness",
    "relevance_score": "Answer Relevancy",
    "recall_score": "Context Recall",
})

fig_model = px.bar(
    model_agg, x="model_used", y="score", color="metric",
    barmode="group", range_y=[0, 1],
    labels={"model_used": "Model", "score": "Score"},
    title="RAGAS Scores by Model",
    color_discrete_sequence=px.colors.qualitative.Set2,
)
st.plotly_chart(fig_model, use_container_width=True)

# ── 3. RAGAS scores by chunking strategy ─────────────────────────────────────

st.header("RAGAS Scores by Chunking Strategy")

col_l, col_r = st.columns(2)

strategy_agg = (
    df.groupby("chunking_strategy")[["groundedness_score", "relevance_score", "recall_score"]]
    .mean()
    .reset_index()
    .melt(id_vars="chunking_strategy", var_name="metric", value_name="score")
)
strategy_agg["metric"] = strategy_agg["metric"].map({
    "groundedness_score": "Faithfulness",
    "relevance_score": "Answer Relevancy",
    "recall_score": "Context Recall",
})

fig_strat = px.bar(
    strategy_agg, x="chunking_strategy", y="score", color="metric",
    barmode="group", range_y=[0, 1],
    labels={"chunking_strategy": "Strategy", "score": "Score"},
    title="By Chunking Strategy",
    color_discrete_sequence=px.colors.qualitative.Pastel,
)
col_l.plotly_chart(fig_strat, use_container_width=True)

doc_agg = (
    df.groupby("doc_type")[["groundedness_score", "relevance_score", "recall_score"]]
    .mean()
    .reset_index()
    .melt(id_vars="doc_type", var_name="metric", value_name="score")
)
doc_agg["metric"] = doc_agg["metric"].map({
    "groundedness_score": "Faithfulness",
    "relevance_score": "Answer Relevancy",
    "recall_score": "Context Recall",
})

fig_doc = px.bar(
    doc_agg, x="doc_type", y="score", color="metric",
    barmode="group", range_y=[0, 1],
    labels={"doc_type": "Document Type", "score": "Score"},
    title="By Document Type",
    color_discrete_sequence=px.colors.qualitative.Safe,
)
col_r.plotly_chart(fig_doc, use_container_width=True)

# ── 4. Basic vs multimodal parsing comparison ─────────────────────────────────

st.header("Basic Parsing vs Multimodal Parsing")

if "parsing_mode" in df.columns and df["parsing_mode"].nunique() > 1:
    parse_agg = (
        df.groupby("parsing_mode")[["groundedness_score", "relevance_score", "recall_score"]]
        .mean().reset_index()
        .melt(id_vars="parsing_mode", var_name="metric", value_name="score")
    )
    parse_agg["metric"] = parse_agg["metric"].map({
        "groundedness_score": "Faithfulness",
        "relevance_score": "Answer Relevancy",
        "recall_score": "Context Recall",
    })
    fig_parse = px.bar(
        parse_agg, x="parsing_mode", y="score", color="metric",
        barmode="group", range_y=[0, 1],
        labels={"parsing_mode": "Parsing Mode", "score": "Score"},
        title="Basic (text-only) vs Multimodal Parsing — RAGAS Score Comparison",
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    st.plotly_chart(fig_parse, use_container_width=True)

    # Concrete example: find a question where multimodal beat basic most
    if "query" in df.columns:
        pm_df = df[df["parsing_mode"].isin(["basic", "multimodal"])]
        pivot = pm_df.groupby(["query", "parsing_mode"])["groundedness_score"].mean().unstack(fill_value=0)
        if "multimodal" in pivot.columns and "basic" in pivot.columns:
            pivot["gain"] = pivot["multimodal"] - pivot["basic"]
            best_q = pivot["gain"].idxmax()
            gain_val = pivot.loc[best_q, "gain"]
            if gain_val > 0.05:
                st.info(
                    f"**Biggest multimodal win:** \"{best_q[:120]}\"  \n"
                    f"Basic: `{pivot.loc[best_q,'basic']:.2f}` → Multimodal: `{pivot.loc[best_q,'multimodal']:.2f}` "
                    f"(+{gain_val:.2f} faithfulness). "
                    "The answer was likely in a table or figure that basic parsing could not read."
                )
else:
    st.info("Auto-evaluation automatically runs both basic and multimodal modes. Run it once to see the comparison.")

# ── 5. Failure breakdown ──────────────────────────────────────────────────────

st.header("Failure Mode Breakdown")

failure_data = load_failures()

col_pie, col_table = st.columns([1, 1])

if failure_data.get("breakdown"):
    breakdown = failure_data["breakdown"]
    labels = list(breakdown.keys())
    values = [v["count"] for v in breakdown.values()]
    fig_pie = px.pie(
        names=labels, values=values,
        title=f"Failure Types (total={failure_data['total']})",
        color_discrete_sequence=px.colors.qualitative.Plotly,
    )
    col_pie.plotly_chart(fig_pie, use_container_width=True)
    rows_tbl = [{"Failure Type": k, "Count": v["count"], "Percentage": f"{v['pct']}%"}
                for k, v in breakdown.items()]
    col_table.dataframe(pd.DataFrame(rows_tbl), use_container_width=True)

    # Show one real example per failure type
    with st.expander("Real examples for each failure type"):
        for ft in breakdown.keys():
            ex = df[df["failure_type"] == ft].sort_values("groundedness_score").head(1)
            if not ex.empty:
                row = ex.iloc[0]
                st.markdown(f"**{ft}** — `{row.get('query','')[:100]}`  \n"
                            f"Model: `{row.get('model_used','')}` | "
                            f"Faithfulness: `{row.get('groundedness_score',0):.2f}` | "
                            f"{row.get('failure_explanation','')[:200]}")
                st.markdown("---")

# ── 6. Sample failures table ──────────────────────────────────────────────────

st.header("Sample Failures with Explanations")

failures_df = df[df["failure_type"] != "none"].sort_values("groundedness_score")

if failures_df.empty:
    st.success("No failures detected in the filtered results!")
else:
    failures_dedup = (
        failures_df.sort_values("groundedness_score")
        .drop_duplicates(subset=["query"], keep="first")
        .head(20).reset_index(drop=True)
    )
    show_cols = ["query", "model_used", "chunking_strategy", "parsing_mode",
                 "groundedness_score", "relevance_score", "recall_score",
                 "failure_type", "failure_explanation"]
    available = [c for c in show_cols if c in failures_dedup.columns]
    st.caption(f"Showing {len(failures_dedup)} unique failing questions — worst model per question")
    st.dataframe(failures_dedup[available], use_container_width=True)

# ── 7. Experiment Insights Table ──────────────────────────────────────────────

st.header("Experiment Insights — Best vs Worst Combinations")

insights = findings_data.get("insights_table", [])
if insights:
    st.dataframe(pd.DataFrame(insights), use_container_width=True)
else:
    st.info("Run Auto-Evaluation to populate this table.")

# ── 8. Retrieval Quality Analysis ─────────────────────────────────────────────

st.header("Retrieval Quality by Chunking Strategy")

rq = findings_data.get("retrieval_quality", [])
if rq:
    rq_df = pd.DataFrame(rq)
    col_rq1, col_rq2 = st.columns(2)
    fig_rq = px.bar(rq_df, x="strategy", y=["avg_faithfulness", "avg_recall"],
                    barmode="group", range_y=[0, 1],
                    labels={"value": "Score", "variable": "Metric", "strategy": "Chunking Strategy"},
                    title="Faithfulness & Recall by Chunking Strategy",
                    color_discrete_sequence=px.colors.qualitative.Set1)
    col_rq1.plotly_chart(fig_rq, use_container_width=True)
    fig_rq2 = px.bar(rq_df, x="strategy", y="pct_above_threshold",
                     labels={"pct_above_threshold": "% Answers Above 0.5 Faithfulness", "strategy": "Strategy"},
                     title="% Queries Where Model Answer Was Faithful",
                     color_discrete_sequence=["#00CC96"])
    col_rq2.plotly_chart(fig_rq2, use_container_width=True)
    st.dataframe(rq_df.rename(columns={
        "strategy": "Strategy", "avg_faithfulness": "Avg Faithfulness",
        "avg_recall": "Avg Recall", "n_experiments": "# Experiments",
        "pct_above_threshold": "% Above Threshold"
    }), use_container_width=True)
else:
    st.info("Run Auto-Evaluation with 3+ questions to see retrieval quality analysis.")

# ── 8. Interactive query panel ─────────────────────────────────────────────────

def _render_sources(sources: list[dict]) -> None:
    """Show exactly where each answer came from — paragraph, table, or image."""
    if not sources:
        return
    import base64 as _b64

    # Separate by type for cleaner display
    text_sources  = [s for s in sources if s.get("content_type") == "text"]
    table_sources = [s for s in sources if s.get("content_type") == "table"]
    img_sources   = [s for s in sources if s.get("content_type") in ("image", "screenshot")]

    with st.expander(f"📎 Where did this answer come from? ({len(sources)} sources)"):

        if text_sources:
            st.markdown("#### 📄 Text passages retrieved")
            for s in text_sources:
                st.markdown(
                    f"**`{s.get('doc','')}`** — page {s.get('page','?')} "
                    f"*(relevance: {s.get('rrf_score',0)})*"
                )
                text = s.get("text", "")
                # Show as a styled blockquote
                st.markdown(
                    f"<div style='background:#f0f2f6;border-left:4px solid #4e8cff;"
                    f"padding:10px 16px;border-radius:4px;font-size:0.9em'>{text[:600]}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown("")

        if table_sources:
            st.markdown("#### 📊 Tables retrieved")
            for s in table_sources:
                st.markdown(f"**`{s.get('doc','')}`** — page {s.get('page','?')}")
                st.markdown(s.get("table_md", ""))
                st.markdown("")

        if img_sources:
            is_gemini_page = any("gemini-vision" in s.get("chunk_id","") for s in img_sources)
            if is_gemini_page:
                st.markdown("#### 🖼️ Page image sent to Gemini — verify the answer here")
            else:
                st.markdown("#### 🖼️ Images / page screenshots")
            cols = st.columns(min(len(img_sources), 2))
            for i, s in enumerate(img_sources):
                b64 = s.get("image_b64", "")
                caption = (
                    f"📄 {s.get('doc','')}  |  Page {s.get('page','?')}  |  "
                    + (s.get("text_preview","") or "")
                )
                if b64:
                    cols[i % 2].image(_b64.b64decode(b64), caption=caption, use_container_width=True)
                else:
                    cols[i % 2].caption("(no image)")


st.header("Try a Live Query")

ALL_MODELS = ["llama3-8b", "llama3-70b", "llama4-scout", "qwen3-32b", "compound", "gemini-flash"]
MODEL_LABELS = {
    "llama3-8b":    "Llama 3.1 8B (Groq) — fast, lightweight",
    "llama3-70b":   "Llama 3.3 70B (Groq) — strong reasoning",
    "llama4-scout": "Llama 4 Scout 17B (Groq) — latest Meta model",
    "qwen3-32b":    "Qwen3 32B (Groq) — Alibaba, strong on structured data",
    "compound":     "Compound Mini (Groq) — agentic reasoning",
    "gemini-flash": "Gemini 2.5 Flash (Google) — multimodal, reads charts & images",
}

with st.form("query_form"):
    question = st.text_input("Question", placeholder="What is the total revenue reported?")

    col_a, col_b = st.columns(2)
    mode = col_a.radio("Query mode", ["Compare ALL models", "Single model"], horizontal=True)
    q_model = col_b.selectbox("Model (single mode only)", ALL_MODELS,
                               format_func=lambda k: MODEL_LABELS[k])

    col_c, col_d = st.columns(2)
    q_strategy = col_c.selectbox("Chunking strategy", ["fixed", "overlap", "semantic"])
    q_parsing = col_d.selectbox("Parsing mode", ["multimodal", "basic"],
                                 help="Multimodal = text + tables + images (use for charts). Basic = text only.")
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question:
    models_to_query = ALL_MODELS if mode == "Compare ALL models" else [q_model]

    results = {}
    errors = {}

    progress = st.progress(0, text="Querying models...")
    for i, model in enumerate(models_to_query):
        progress.progress((i + 1) / len(models_to_query), text=f"Asking {MODEL_LABELS[model].split('—')[0].strip()}...")
        try:
            resp = requests.post(
                f"{API_BASE}/query",
                json={"question": question, "model": model,
                      "strategy": q_strategy, "parsing_mode": q_parsing},
                timeout=90,
            )
            resp.raise_for_status()
            results[model] = resp.json()
        except Exception as e:
            errors[model] = str(e)
    progress.empty()

    if mode == "Compare ALL models":
        st.subheader("Model Comparison")
        st.caption(f"Question: **{question}**  |  Strategy: `{q_strategy}`  |  Parsing: `{q_parsing}`")

        # Determine best answer by relevance score if available
        best_model = None
        best_score = -1
        for model, data in results.items():
            score = data.get("relevance_score", 0) or 0
            if score > best_score:
                best_score = score
                best_model = model

        # Show gemini-flash as "best for visual" if it succeeded and parsing=multimodal
        if q_parsing == "multimodal" and "gemini-flash" in results:
            best_model = "gemini-flash"

        cols = st.columns(len(models_to_query))
        for col, model in zip(cols, models_to_query):
            label = MODEL_LABELS[model].split("(")[0].strip()
            is_best = model == best_model

            if is_best:
                col.markdown(f"### ✅ {label}")
                col.success("**BEST ANSWER**")
            else:
                col.markdown(f"### {label}")

            if model in results:
                answer = results[model].get("answer", "No answer")
                col.markdown(answer)
                score = results[model].get("relevance_score")
                if score is not None:
                    col.metric("Relevance", f"{score:.2f}")
            else:
                col.error(f"Failed: {errors.get(model, 'unknown error')}")

    else:
        # Single model view
        data = results.get(q_model)
        if data:
            label = MODEL_LABELS[q_model]
            st.subheader(f"Answer from {label.split('—')[0].strip()}")
            if q_parsing == "multimodal" and q_model == "gemini-flash":
                st.info("Gemini 2.5 Flash — reads charts and images visually.")
            st.write(data["answer"])
        elif q_model in errors:
            st.error(f"Query failed: {errors[q_model]}")
