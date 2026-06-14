import numpy as np
from app.embedding.base import EmbeddingModel

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("BAAI/bge-large-en-v1.5")
    return _model


class BGELargeEmbedder(EmbeddingModel):
    name = "bge-large"
    dim = 1024

    def encode(self, texts: list[str]) -> np.ndarray:
        # BGE requires this prefix for passage encoding
        prefixed = [f"Represent this sentence for retrieval: {t}" for t in texts]
        return _get_model().encode(prefixed, normalize_embeddings=True).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        # BGE uses a different prefix for queries
        prefixed = [f"Represent this question for retrieving relevant passages: {query}"]
        return _get_model().encode(prefixed, normalize_embeddings=True).astype(np.float32)
