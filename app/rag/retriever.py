"""
Hybrid retrieval: FAISS (dense) + BM25 (sparse) → Cohere rerank.

Why hybrid?
- Dense (CLIP): catches semantic similarity, survives paraphrase
- Sparse (BM25): catches exact keyword matches; critical for named entities
  (ticker symbols, regulation names, section numbers in SEC/CFPB docs)
- Rerank: Cohere cross-encoder re-scores top-N with full query↔passage
  attention, fixing the false positives that slip through both

Score fusion uses Reciprocal Rank Fusion (RRF):
  score = Σ 1 / (k + rank_i)   where k=60 (empirically stable)
RRF is rank-based so it doesn't require calibrating different score scales.
"""

import logging

import numpy as np
from rank_bm25 import BM25Okapi

# embed_text must load before faiss (Apple Silicon BLAS conflict)
from app.parsing.embedder import embed_text
from app.rag.indexer import RAGIndex
from app.types import RetrievedChunk, TextChunk  # noqa: F401

logger = logging.getLogger(__name__)

_RRF_K = 60


class HybridRetriever:
    """Combines FAISS + BM25 retrieval with optional Cohere reranking."""

    def __init__(self, index: RAGIndex, cohere_api_key: str = ""):
        self.index = index
        self._cohere_client = None
        if cohere_api_key:
            try:
                import cohere
                self._cohere_client = cohere.Client(api_key=cohere_api_key)
            except ImportError:
                logger.warning("cohere package not installed; skipping rerank")

        # Build BM25 over text chunks only (images can't be tokenised)
        self._text_chunks = [c for c in index.chunk_store if c.text]
        tokenized = [c.text.lower().split() for c in self._text_chunks]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def retrieve(
        self,
        query: str,
        top_k_faiss: int = 10,
        top_k_bm25: int = 10,
        top_k_rerank: int = 5,
    ) -> list[RetrievedChunk]:
        query_vec = embed_text([query])

        # --- Dense retrieval ---
        faiss_results = self.index.search(query_vec, top_k=top_k_faiss)
        faiss_ranked: dict[str, int] = {
            chunk.chunk_id: rank for rank, (_, chunk) in enumerate(faiss_results)
        }

        # --- Sparse retrieval ---
        bm25_ranked: dict[str, int] = {}
        if self._bm25 is not None:
            scores = self._bm25.get_scores(query.lower().split())
            top_indices = np.argsort(scores)[::-1][:top_k_bm25]
            for rank, idx in enumerate(top_indices):
                bm25_ranked[self._text_chunks[idx].chunk_id] = rank

        # --- RRF fusion ---
        all_ids = set(faiss_ranked) | set(bm25_ranked)
        rrf_scores: dict[str, float] = {}
        for cid in all_ids:
            score = 0.0
            if cid in faiss_ranked:
                score += 1.0 / (_RRF_K + faiss_ranked[cid])
            if cid in bm25_ranked:
                score += 1.0 / (_RRF_K + bm25_ranked[cid])
            rrf_scores[cid] = score

        # Build lookup for chunks
        chunk_lookup: dict[str, TextChunk] = {
            c.chunk_id: c for _, c in faiss_results
        }
        for cid in bm25_ranked:
            if cid not in chunk_lookup:
                idx = next(i for i, c in enumerate(self._text_chunks) if c.chunk_id == cid)
                chunk_lookup[cid] = self._text_chunks[idx]

        fused = sorted(all_ids, key=lambda cid: rrf_scores[cid], reverse=True)
        top_fused = fused[:max(top_k_rerank * 2, top_k_faiss)]

        retrieved = [
            RetrievedChunk(
                chunk=chunk_lookup[cid],
                faiss_rank=faiss_ranked.get(cid),
                bm25_rank=bm25_ranked.get(cid),
                rrf_score=rrf_scores[cid],
            )
            for cid in top_fused
        ]

        # --- Cohere rerank ---
        if self._cohere_client and retrieved:
            docs = [r.chunk.text or "" for r in retrieved]
            try:
                resp = self._cohere_client.rerank(
                    query=query,
                    documents=docs,
                    top_n=top_k_rerank,
                    model="rerank-english-v3.0",
                )
                reranked = []
                for hit in resp.results:
                    r = retrieved[hit.index]
                    r.rerank_score = hit.relevance_score
                    reranked.append(r)
                return reranked
            except Exception as e:
                logger.warning("Cohere rerank failed: %s — using RRF order", e)

        return retrieved[:top_k_rerank]
