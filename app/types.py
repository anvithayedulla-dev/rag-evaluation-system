"""
Shared dataclass types kept separate from ML imports.
This lets tests import just these types without pulling in torch/fitz.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExtractedChunk:
    chunk_id: str
    doc_path: str
    page_num: int
    content_type: str
    text: Optional[str]
    image_b64: Optional[str]
    metadata: dict = field(default_factory=dict)


@dataclass
class TextChunk:
    chunk_id: str
    doc_path: str
    page_num: int
    content_type: str
    strategy: str
    text: Optional[str]
    image_b64: Optional[str]
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk: "TextChunk"
    faiss_rank: Optional[int]
    bm25_rank: Optional[int]
    rrf_score: float
    rerank_score: Optional[float] = None
