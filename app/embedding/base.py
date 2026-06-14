from abc import ABC, abstractmethod
import numpy as np


class EmbeddingModel(ABC):
    name: str
    dim: int

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return float32 array of shape (N, dim)."""
        ...

    def encode_query(self, query: str) -> np.ndarray:
        """Some models use different prefixes for queries vs documents."""
        return self.encode([query])
