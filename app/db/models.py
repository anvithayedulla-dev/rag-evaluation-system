"""SQLAlchemy ORM models — full research-grade schema."""

from datetime import datetime
from sqlalchemy import Column, Integer, Float, String, DateTime, Text, Boolean
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class ExperimentRun(Base):
    """One complete experiment: question x chunker x embedder x model."""
    __tablename__ = "experiment_runs"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    run_id           = Column(String(36), unique=True, nullable=False)
    timestamp        = Column(DateTime, default=datetime.utcnow, nullable=False)
    benchmark_id     = Column(String(36), nullable=True)

    # Document
    doc_path         = Column(String(512), nullable=True)
    doc_type         = Column(String(32), nullable=False, default="general")
    parsing_mode     = Column(String(16), nullable=False, default="multimodal")

    # Pipeline config
    chunking_strategy  = Column(String(32), nullable=False)
    chunk_size         = Column(Integer, nullable=True)
    chunk_overlap      = Column(Integer, nullable=True)
    embedding_model    = Column(String(64), nullable=False, default="minilm")
    reranker_used      = Column(Boolean, default=False)

    # Query
    question         = Column(Text, nullable=False)
    ground_truth     = Column(Text, nullable=True)
    question_source  = Column(String(16), nullable=True)  # text | visual

    # Retrieval
    retrieved_chunk_ids   = Column(Text, nullable=True)   # JSON list
    retrieved_chunk_texts = Column(Text, nullable=True)   # JSON list
    retrieval_precision   = Column(Float, nullable=True)
    retrieval_recall      = Column(Float, nullable=True)
    retrieval_mrr         = Column(Float, nullable=True)
    retrieval_ndcg        = Column(Float, nullable=True)
    retrieval_latency_ms  = Column(Integer, nullable=True)

    # Generation
    model_used            = Column(String(64), nullable=False)
    answer                = Column(Text, nullable=True)
    generation_latency_ms = Column(Integer, nullable=True)

    # RAGAS scores
    faithfulness      = Column(Float, nullable=True)
    answer_relevancy  = Column(Float, nullable=True)
    context_recall    = Column(Float, nullable=True)

    # Hallucination
    hallucination_score     = Column(Float, nullable=True)
    hallucination_verdict   = Column(String(16), nullable=True)  # clean|minor|severe
    hallucinated_sentences  = Column(Text, nullable=True)        # JSON

    # Failure classification
    failure_category    = Column(String(32), nullable=True)
    failure_subcategory = Column(String(64), nullable=True)
    failure_evidence    = Column(Text, nullable=True)

    # Legacy columns (kept for backward compat with old dashboard queries)
    query              = Column(Text, nullable=True)
    model_used_legacy  = Column("model_used_old", String(64), nullable=True)
    chunking_strategy_legacy = Column("chunking_strategy_old", String(32), nullable=True)
    groundedness_score = Column(Float, nullable=True)
    relevance_score    = Column(Float, nullable=True)
    recall_score       = Column(Float, nullable=True)
    failure_type       = Column(String(64), nullable=True)
    failure_explanation = Column(Text, nullable=True)


# Alias so legacy logger.py import still works
ExperimentResult = ExperimentRun


class BenchmarkRun(Base):
    """Groups multiple ExperimentRuns into one benchmark batch."""
    __tablename__ = "benchmark_runs"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    benchmark_id  = Column(String(36), unique=True, nullable=False)
    timestamp     = Column(DateTime, default=datetime.utcnow, nullable=False)
    doc_type      = Column(String(32), nullable=True)
    n_questions   = Column(Integer, nullable=True)
    n_experiments = Column(Integer, nullable=True)
    status        = Column(String(16), default="running")  # running|complete|failed
    summary_json  = Column(Text, nullable=True)
