from app.embedding.base import EmbeddingModel

_REGISTRY: dict[str, type[EmbeddingModel]] = {}

# Lazy-import so unused models don't load on startup
def _register_all():
    from app.embedding.minilm import MiniLMEmbedder
    from app.embedding.bge_large import BGELargeEmbedder
    from app.embedding.e5_large import E5LargeEmbedder
    from app.embedding.multilingual import MultilingualEmbedder
    for cls in [MiniLMEmbedder, BGELargeEmbedder, E5LargeEmbedder, MultilingualEmbedder]:
        _REGISTRY[cls.name] = cls

_register_all()

ALL_EMBEDDING_MODELS = list(_REGISTRY.keys())  # ["minilm", "bge-large", "e5-large"]


def get_embedder(name: str) -> EmbeddingModel:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown embedder '{name}'. Available: {ALL_EMBEDDING_MODELS}")
    return _REGISTRY[name]()


def get_dim(name: str) -> int:
    return _REGISTRY[name].dim
