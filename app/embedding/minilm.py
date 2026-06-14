import numpy as np
from app.embedding.base import EmbeddingModel

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


class MiniLMEmbedder(EmbeddingModel):
    name = "minilm"
    dim = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        return _get_model().encode(texts, normalize_embeddings=True).astype(np.float32)
