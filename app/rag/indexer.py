"""
FAISS index builder and persister.

One index per chunking strategy. Each index stores:
- FAISS flat L2 index (exact NN, fine for <1M docs)
- Parallel list of TextChunk metadata (chunk_store)
- BM25 index over text chunks for hybrid retrieval

Why FAISS flat over HNSW for this project?
- Flat gives exact results, making evaluation scores reproducible.
- HNSW is faster but approximate — comparison across strategies would
  conflate indexing quality with approximate search error.
- Swap to IndexHNSWFlat for production.
"""

import json
import logging
import pickle
from pathlib import Path

# IMPORTANT: embed_text must be imported BEFORE faiss on Apple Silicon.
# Both use BLAS/LAPACK; loading faiss first causes a memory allocator conflict
# with PyTorch that results in a segfault when the model is later loaded.
from app.parsing.embedder import embed_text  # loads torch/sentence-transformers first

import faiss
import numpy as np

from app.types import TextChunk

logger = logging.getLogger(__name__)

EMBED_DIM = 384  # sentence-transformers all-MiniLM-L6-v2 output dimension


class RAGIndex:
    """Encapsulates FAISS + metadata store for one chunking strategy."""

    def __init__(self, strategy: str, embed_dim: int = EMBED_DIM):
        self.strategy = strategy
        self.embed_dim = embed_dim
        self.faiss_index = faiss.IndexFlatL2(embed_dim)
        self.chunk_store: list[TextChunk] = []

    def add_chunks(self, chunks: list[TextChunk], embedder=None) -> None:
        """embedder: optional EmbeddingModel instance; defaults to MiniLM."""
        text_chunks = [c for c in chunks if c.text]
        visual_chunks = [c for c in chunks if not c.text and c.image_b64]
        self.chunk_store.extend(visual_chunks)

        if not text_chunks:
            return

        texts = [c.text for c in text_chunks]
        if embedder is not None:
            matrix = embedder.encode(texts).astype(np.float32)
        else:
            matrix = embed_text(texts).astype(np.float32)

        self.faiss_index.add(matrix)
        self.chunk_store.extend(text_chunks)
        logger.info("Added %d text vectors to %s index (total=%d)",
                    len(text_chunks), self.strategy, self.faiss_index.ntotal)

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> list[tuple[float, TextChunk]]:
        """Return (distance, chunk) pairs sorted by ascending distance."""
        if self.faiss_index.ntotal == 0:
            return []
        q = query_vec.reshape(1, -1).astype(np.float32)
        distances, indices = self.faiss_index.search(q, min(top_k, self.faiss_index.ntotal))
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0:
                results.append((float(dist), self.chunk_store[idx]))
        return results

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(directory / f"{self.strategy}.faiss"))
        with open(directory / f"{self.strategy}_chunks.pkl", "wb") as f:
            pickle.dump(self.chunk_store, f)
        logger.info("Saved %s index to %s", self.strategy, directory)

    @classmethod
    def load(cls, strategy: str, directory: str | Path) -> "RAGIndex":
        directory = Path(directory)
        instance = cls(strategy)
        instance.faiss_index = faiss.read_index(str(directory / f"{strategy}.faiss"))
        with open(directory / f"{strategy}_chunks.pkl", "rb") as f:
            instance.chunk_store = pickle.load(f)
        logger.info("Loaded %s index (%d vectors)", strategy, instance.faiss_index.ntotal)
        return instance


def build_indexes(
    chunks_by_strategy: dict[str, list[TextChunk]],
    save_dir: str | Path = "data/indexes",
) -> dict[str, RAGIndex]:
    """Build and persist one RAGIndex per chunking strategy."""
    indexes: dict[str, RAGIndex] = {}
    for strategy, chunks in chunks_by_strategy.items():
        idx = RAGIndex(strategy)
        idx.add_chunks(chunks)
        idx.save(save_dir)
        indexes[strategy] = idx
    return indexes


def load_indexes(
    strategies: list[str],
    save_dir: str | Path = "data/indexes",
) -> dict[str, RAGIndex]:
    return {s: RAGIndex.load(s, save_dir) for s in strategies}
