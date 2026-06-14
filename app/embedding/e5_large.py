import numpy as np
from app.embedding.base import EmbeddingModel

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("intfloat/e5-large-v2")
    return _model


class E5LargeEmbedder(EmbeddingModel):
    name = "e5-large"
    dim = 1024

    def encode(self, texts: list[str]) -> np.ndarray:
        # E5 requires "passage: " prefix for documents
        prefixed = [f"passage: {t}" for t in texts]
        return _get_model().encode(prefixed, normalize_embeddings=True).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        # E5 requires "query: " prefix for queries
        return _get_model().encode([f"query: {query}"], normalize_embeddings=True).astype(np.float32)
