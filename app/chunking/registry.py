from typing import Callable

from app.chunking.fixed import fixed_split
from app.chunking.recursive import recursive_split
from app.chunking.semantic import semantic_split
from app.chunking.sliding_window import sliding_window_split
from app.chunking.section_aware import section_aware_split

# name → (callable, default kwargs)
_REGISTRY: dict[str, tuple[Callable, dict]] = {
    "fixed":         (fixed_split,          {"size": 512,  "overlap": 0}),
    "overlap":       (fixed_split,          {"size": 512,  "overlap": 100}),
    "recursive":     (recursive_split,      {"size": 512,  "overlap": 50}),
    "semantic":      (semantic_split,       {"max_size": 700}),
    "sliding_window":(sliding_window_split, {"size": 256,  "stride": 128}),
    "section_aware": (section_aware_split,  {"max_size": 700}),
}

ALL_CHUNKING_STRATEGIES = list(_REGISTRY.keys())


def get_chunker(name: str) -> tuple[Callable, dict]:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown chunking strategy '{name}'. Available: {ALL_CHUNKING_STRATEGIES}")
    return _REGISTRY[name]


def chunk_text(text: str, strategy: str, **overrides) -> list[str]:
    """Split text using named strategy. kwargs override defaults."""
    fn, defaults = get_chunker(strategy)
    kwargs = {**defaults, **overrides}
    return fn(text, **kwargs)
