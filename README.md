# RAG Evaluation & Failure Intelligence System

Compare 3 chunking strategies × 3 LLM models × 3 document types. Evaluate with RAGAS. Classify failure types. Visualise in Streamlit.

---

## Architecture

```
PDF Documents
      │
      ▼
┌─────────────────────────────────────────────┐
│           Parsing Pipeline                  │
│  PyMuPDF → text blocks + embedded images   │
│  pdfplumber → tables (markdown format)      │
│  PyMuPDF pixmap → full-page screenshots     │
└────────────────┬────────────────────────────┘
                 │ ExtractedChunk[]
                 ▼
┌─────────────────────────────────────────────┐
│         Chunking (3 strategies)             │
│  Fixed (512, 0 overlap)                     │
│  Overlap (512, 100 overlap)                 │
│  Semantic (paragraph/section boundaries)    │
└────────────────┬────────────────────────────┘
                 │ TextChunk[]
                 ▼
┌─────────────────────────────────────────────┐
│         CLIP Embeddings                     │
│  Text/Tables → CLIP text encoder            │
│  Images/Screenshots → CLIP image encoder    │
│  → unified 512-d vector space               │
└────────────────┬────────────────────────────┘
                 │ float32[N, 512]
                 ▼
┌─────────────────────────────────────────────┐
│      3 FAISS Flat Indexes (one per          │
│      chunking strategy)                     │
└────────────────┬────────────────────────────┘
                 │
        ┌────────┴────────┐
        ▼                 ▼
   FAISS dense         BM25 sparse
   retrieval           retrieval
        └────────┬────────┘
                 │ RRF fusion
                 ▼
          Cohere Rerank
                 │
                 ▼
┌─────────────────────────────────────────────┐
│         LLM Generation                      │
│  Llama 3.1 8B (Groq)                        │
│  Mixtral 8x7B (Groq)                        │
│  Gemini 2.0 Flash (Google) ← multimodal    │
└────────────────┬────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────┐
│         RAGAS Evaluation                    │
│  Judge: Gemini Flash                        │
│  Faithfulness / Answer Relevancy /          │
│  Context Recall                             │
└────────────────┬────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────┐
│         Failure Classifier                  │
│  wrong_chunk_boundary                       │
│  missing_context                            │
│  semantic_mismatch                          │
│  llm_hallucination                          │
│  document_structure_failure                 │
└────────────────┬────────────────────────────┘
                 │
         SQLite DB ← FastAPI ← Streamlit
```

---

## Quick Start

### 1. Install dependencies
```bash
cd rag-evaluation-system
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set API keys
```bash
cp .env.template .env
# Edit .env and fill in your keys:
# GROQ_API_KEY   → https://console.groq.com (free)
# GOOGLE_API_KEY → https://aistudio.google.com (free)
# COHERE_API_KEY → https://dashboard.cohere.com (free)
```

### 3. Download free public documents
```bash
python ingest_docs.py
# Or manually place PDFs in:
#   data/sec/     ← SEC 10-K filings from EDGAR
#   data/cfpb/    ← CFPB reports from consumerfinance.gov
#   data/policy/  ← Any government policy PDFs
```

### 4. Start the API
```bash
uvicorn app.main:app --reload
# → http://localhost:8000
# → http://localhost:8000/docs (Swagger UI)
```

### 5. Ingest a document via API
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@data/sec/apple_10k_2023.pdf" \
  -F "doc_type=sec" \
  -F "parsing_mode=multimodal"
```

### 6. Run the full experiment
```bash
python run_experiment.py \
  --models llama3 mixtral gemini-flash \
  --parsing-modes multimodal basic
```

### 7. Launch the dashboard
```bash
streamlit run dashboard/app.py
# → http://localhost:8501
```

---

## Docker

```bash
# Fill in .env first, then:
docker-compose up --build

# API:       http://localhost:8000
# Dashboard: http://localhost:8501
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/query` | Ask a question; get answer + retrieved sources |
| POST | `/evaluate` | Run RAGAS on an answer you supply |
| GET  | `/compare?question=...` | Run same question through all 3 models |
| GET  | `/failures` | Failure type breakdown (counts + %) |
| GET  | `/results` | All logged experiment rows (paginated) |
| POST | `/ingest` | Upload a PDF and index it |
| GET  | `/health` | Health check |

### POST /query
```json
{
  "question": "What is Apple's total revenue?",
  "model": "llama3",
  "strategy": "overlap",
  "parsing_mode": "multimodal",
  "doc_type": "sec"
}
```

---

## Running Tests
```bash
pytest tests/ -v
```

---

## Key Design Decisions (Interview Talking Points)

### Why CLIP for all content types?
CLIP's contrastive training aligns text and image embeddings in the same 512-d vector space. This means a single FAISS index handles text blocks, markdown tables, embedded images, and page screenshots. A question about a revenue chart can retrieve both the image and the surrounding text paragraph in one search pass.

### Why 3 chunking strategies?
Chunking is the single highest-leverage hyperparameter in RAG. Fixed chunking (no overlap) is fast but splits sentences at arbitrary boundaries. Overlap chunking reduces boundary failures at the cost of ~20% index redundancy. Semantic chunking preserves paragraph integrity — best for structured documents like SEC filings where section boundaries carry meaning.

### Why RRF for score fusion?
Reciprocal Rank Fusion (`score = Σ 1/(k + rank)`) is rank-based, so it doesn't require calibrating FAISS L2 distances against BM25 Okapi scores (different units, different scales). RRF empirically outperforms weighted linear combination for retrieval fusion.

### Why Gemini Flash as RAGAS judge?
Cross-model judging reduces self-serving bias (a model shouldn't judge its own answers). Gemini Flash is free at 15 req/min — enough for 50 questions with rate limiting. Faithfulness evaluation requires the judge to verify each claim in the answer against the context, which Flash handles well at low cost.

### Why FAISS Flat over HNSW?
Exact nearest neighbour gives reproducible evaluation scores. HNSW approximation would conflate index quality differences with approximate search variance, making the chunking ablation study unreliable. Swap to `IndexHNSWFlat` for production with >500k documents.

---

## Project Structure
```
rag-evaluation-system/
├── app/
│   ├── api/routes.py          FastAPI endpoints
│   ├── core/llm.py            Groq + Gemini wrappers
│   ├── core/experiment.py     Full experiment runner
│   ├── rag/chunker.py         3 chunking strategies
│   ├── rag/indexer.py         FAISS index builder
│   ├── rag/retriever.py       Hybrid BM25+FAISS+Rerank
│   ├── parsing/extractor.py   PyMuPDF + pdfplumber
│   ├── parsing/embedder.py    CLIP embeddings
│   ├── eval/ragas_eval.py     RAGAS metrics
│   ├── eval/failure_classifier.py  5 failure modes
│   ├── db/models.py           SQLAlchemy ORM
│   ├── db/session.py          SQLite session factory
│   ├── db/logger.py           Result logging helpers
│   ├── config.py              Pydantic settings
│   └── main.py                FastAPI app
├── dashboard/app.py           Streamlit dashboard
├── data/
│   ├── sec/                   SEC filing PDFs
│   ├── cfpb/                  CFPB document PDFs
│   ├── policy/                Policy PDFs
│   ├── indexes/               FAISS index files
│   ├── rag_eval.db            SQLite database
│   └── test_questions.json    50 test questions
├── tests/test_pipeline.py     pytest smoke tests
├── run_experiment.py          CLI experiment runner
├── ingest_docs.py             Document downloader
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.template
└── README.md
```
