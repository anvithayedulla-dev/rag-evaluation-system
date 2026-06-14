from abc import ABC, abstractmethod
from typing import Optional


class LLMProvider(ABC):
    name: str
    model_id: str

    @abstractmethod
    def generate(
        self,
        question: str,
        context_chunks: list[str],
        images_b64: Optional[list[str]] = None,
        temperature: float = 0.1,
    ) -> str: ...
