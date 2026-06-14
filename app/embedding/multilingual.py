import numpy as np
from app.embedding.base import EmbeddingModel

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        # Supports 100+ languages including Arabic, Hindi, Chinese, French, Spanish, etc.
        _model = SentenceTransformer("intfloat/multilingual-e5-large")
    return _model


class MultilingualEmbedder(EmbeddingModel):
    name = "multilingual-e5"
    dim = 1024

    def encode(self, texts: list[str]) -> np.ndarray:
        prefixed = [f"passage: {t}" for t in texts]
        return _get_model().encode(prefixed, normalize_embeddings=True).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return _get_model().encode([f"query: {query}"], normalize_embeddings=True).astype(np.float32)
