"""
Text embedder using sentence-transformers (all-MiniLM-L6-v2).

Why sentence-transformers instead of CLIP for text?
- CLIP was designed for image-text alignment, not pure text retrieval.
  sentence-transformers models are trained specifically for semantic similarity
  and consistently outperform CLIP on text retrieval benchmarks.
- CLIP + faiss-cpu conflict on Apple Silicon (memory allocator clash causes
  segfault when both are loaded in the same process).
- all-MiniLM-L6-v2: 384-d, fast, strong retrieval quality, no GPU needed.

EMBED_DIM is set to 384 to match this model. Update indexer.EMBED_DIM if
you switch models.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

_MODEL = None
EMBED_DIM = 384


def _load_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Loaded sentence-transformers all-MiniLM-L6-v2")
    return _MODEL


def embed_text(texts: list[str]) -> np.ndarray:
    """
    Encode a list of strings.
    Returns float32 array of shape (N, 384), L2-normalised.
    """
    model = _load_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vecs.astype(np.float32)


def embed_image_b64(image_b64: str) -> np.ndarray:
    """
    Image embedding — returns a zero vector as placeholder.
    Images are stored in chunk_store and passed directly to Gemini Flash
    for multimodal answering; they don't need to be in the FAISS index.
    """
    return np.zeros((1, EMBED_DIM), dtype=np.float32)
