"""
Three chunking strategies for ablation study.

Interview talking point: chunking is a critical hyperparameter because
retrieval quality is bounded by whether the relevant passage fits entirely
within one chunk. Too small → context split mid-idea. Too large → low
precision (irrelevant text dilutes the answer).

Strategy 1 - Fixed (512, 0 overlap):
  Baseline. Simple, fast, reproducible. Fails at sentence/paragraph
  boundaries — "wrong chunk boundary" failure mode.

Strategy 2 - Overlap (512, 100 overlap):
  Sliding window. Reduces boundary failures but stores ~20% redundant
  text. Increases index size. Good when questions span a boundary.

Strategy 3 - Semantic (paragraph/section):
  Split on double-newlines and markdown headings. Preserves semantic
  units. Variable chunk sizes; long paragraphs may still exceed LLM
  context. Best for structured documents like SEC filings.
"""

import re
import tiktoken
from typing import Literal

from app.types import ExtractedChunk, TextChunk  # noqa: F401 — re-exported

ChunkStrategy = Literal["fixed", "overlap", "semantic"]

# Use cl100k_base (GPT-4 tokenizer) as a proxy for token counting.
# Any tokenizer works here; we just want consistent chunk size estimates.
_enc = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _fixed_split(text: str, size: int, overlap: int) -> list[str]:
    """Token-aware sliding window split."""
    tokens = _enc.encode(text)
    chunks = []
    step = size - overlap
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i: i + size]
        chunks.append(_enc.decode(chunk_tokens))
        if i + size >= len(tokens):
            break
    return chunks


def _semantic_split(text: str) -> list[str]:
    """
    Split on paragraph boundaries (double newline) and markdown headings.
    Merges short paragraphs (<50 tokens) with the next one to avoid
    tiny isolated chunks.
    """
    # Split on section headings or paragraph breaks
    raw = re.split(r"\n{2,}|(?=\n#{1,3} )", text)
    paragraphs = [p.strip() for p in raw if p.strip()]

    merged: list[str] = []
    buffer = ""
    for para in paragraphs:
        buffer = (buffer + "\n\n" + para).strip() if buffer else para
        if _count_tokens(buffer) >= 50:
            merged.append(buffer)
            buffer = ""
    if buffer:
        merged.append(buffer)

    return merged


def chunk_extracted(
    chunks: list[ExtractedChunk],
    strategy: ChunkStrategy,
    fixed_size: int = 512,
    overlap: int = 0,
) -> list[TextChunk]:
    """
    Apply a chunking strategy to a list of ExtractedChunks.

    Non-text chunks (images, screenshots) pass through as-is — CLIP handles
    them at embed time via the image encoder path.
    """
    result: list[TextChunk] = []

    for ec in chunks:
        # Images and screenshots: no text splitting needed
        if ec.content_type in ("image", "screenshot"):
            result.append(TextChunk(
                chunk_id=ec.chunk_id,
                doc_path=ec.doc_path,
                page_num=ec.page_num,
                content_type=ec.content_type,
                strategy=strategy,
                text=None,
                image_b64=ec.image_b64,
                metadata=ec.metadata,
            ))
            continue

        text = ec.text or ""
        if not text.strip():
            continue

        if strategy == "fixed":
            sub_texts = _fixed_split(text, fixed_size, overlap=0)
        elif strategy == "overlap":
            sub_texts = _fixed_split(text, fixed_size, overlap=overlap)
        else:  # semantic
            sub_texts = _semantic_split(text)

        for idx, sub_text in enumerate(sub_texts):
            result.append(TextChunk(
                chunk_id=f"{ec.chunk_id}::chunk{idx}",
                doc_path=ec.doc_path,
                page_num=ec.page_num,
                content_type=ec.content_type,
                strategy=strategy,
                text=sub_text,
                image_b64=None,
                metadata={**ec.metadata, "chunk_index": idx, "token_count": _count_tokens(sub_text)},
            ))

    return result
