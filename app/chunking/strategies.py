"""
All chunking strategies in one place.

Each strategy takes raw text and returns list[str] of chunk texts.
The registry maps strategy name → callable so the pipeline can
swap strategies without if/else chains.
"""

import re
import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


# ── 1. Fixed ──────────────────────────────────────────────────────────────────

def fixed(text: str, size: int = 512, overlap: int = 0) -> list[str]:
    """Token-aware fixed-size split. Baseline — fast, reproducible."""
    tokens = _enc.encode(text)
    step = max(size - overlap, 1)
    chunks = []
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i: i + size]
        chunks.append(_enc.decode(chunk_tokens))
        if i + size >= len(tokens):
            break
    return [c for c in chunks if c.strip()]


# ── 2. Recursive ──────────────────────────────────────────────────────────────

def recursive(text: str, size: int = 512, overlap: int = 50) -> list[str]:
    """
    Recursively split on [\n\n, \n, '. ', ' '] until all chunks fit size.
    Mirrors LangChain RecursiveCharacterTextSplitter without the dependency.
    Better than fixed at preserving sentence boundaries.
    """
    if _count_tokens(text) <= size:
        return [text] if text.strip() else []

    separators = ["\n\n", "\n", ". ", " "]
    sep = next((s for s in separators if s in text), " ")
    parts = text.split(sep)

    chunks, current = [], ""
    for part in parts:
        candidate = (current + sep + part).strip() if current else part.strip()
        if _count_tokens(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # If single part is too long, recurse on it
            if _count_tokens(part) > size:
                chunks.extend(recursive(part, size, overlap))
                current = ""
            else:
                current = part.strip()
    if current:
        chunks.append(current)

    # Add overlap: prepend tail of previous chunk to next chunk
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail_tokens = _enc.encode(chunks[i - 1])[-overlap:]
            tail = _enc.decode(tail_tokens)
            overlapped.append((tail + " " + chunks[i]).strip())
        return overlapped

    return [c for c in chunks if c.strip()]


# ── 3. Semantic (paragraph/section aware) ─────────────────────────────────────

def semantic(text: str, max_size: int = 700) -> list[str]:
    """
    Split on paragraph and heading boundaries, merge short paragraphs.
    Preserves semantic units — best for research papers, legal docs.
    """
    raw = re.split(r"\n{2,}|(?=\n#{1,3} )", text)
    paragraphs = [p.strip() for p in raw if p.strip()]

    merged: list[str] = []
    buffer = ""
    for para in paragraphs:
        candidate = (buffer + "\n\n" + para).strip() if buffer else para
        if _count_tokens(candidate) <= max_size:
            buffer = candidate
        else:
            if buffer:
                merged.append(buffer)
            buffer = para
    if buffer:
        merged.append(buffer)

    return [c for c in merged if c.strip()]


# ── 4. Sliding Window ─────────────────────────────────────────────────────────

def sliding_window(text: str, size: int = 256, stride: int = 128) -> list[str]:
    """
    Dense overlapping windows with small stride.
    Maximises recall at cost of index size (~2× more chunks than fixed).
    Best for short factual questions where answer may span boundaries.
    """
    tokens = _enc.encode(text)
    chunks = []
    for i in range(0, len(tokens), stride):
        window = tokens[i: i + size]
        if len(window) < 16:   # skip tiny tail chunks
            break
        chunks.append(_enc.decode(window))
    return [c for c in chunks if c.strip()]


# ── 5. Section-Aware ─────────────────────────────────────────────────────────

HEADING_RE = re.compile(
    r"^(#{1,4}\s.+|[A-Z][A-Z\s]{4,}:?\s*$|Section\s+\d+|CHAPTER\s+\d+)",
    re.MULTILINE,
)


def section_aware(text: str, max_size: int = 700) -> list[str]:
    """
    Split at detected section headings first, then recursively split
    long sections. Preserves document structure for legal/financial PDFs.
    """
    boundaries = [m.start() for m in HEADING_RE.finditer(text)] + [len(text)]
    if len(boundaries) <= 1:
        return semantic(text, max_size)   # fallback if no headings found

    sections = [
        text[boundaries[i]: boundaries[i + 1]].strip()
        for i in range(len(boundaries) - 1)
        if text[boundaries[i]: boundaries[i + 1]].strip()
    ]

    chunks = []
    for sec in sections:
        if _count_tokens(sec) <= max_size:
            chunks.append(sec)
        else:
            chunks.extend(recursive(sec, size=max_size))
    return [c for c in chunks if c.strip()]


# ── Registry ──────────────────────────────────────────────────────────────────

ALL_STRATEGIES = ["fixed", "recursive", "semantic", "sliding_window", "section_aware"]

STRATEGY_META = {
    "fixed":          {"label": "Fixed (512 tokens)",       "color": "#636EFA"},
    "recursive":      {"label": "Recursive (512, 50 overlap)", "color": "#EF553B"},
    "semantic":       {"label": "Semantic (paragraph)",     "color": "#00CC96"},
    "sliding_window": {"label": "Sliding Window (256, 128 stride)", "color": "#AB63FA"},
    "section_aware":  {"label": "Section-Aware",            "color": "#FFA15A"},
}


def chunk_text(text: str, strategy: str, **kwargs) -> list[str]:
    """Dispatch to the correct strategy function."""
    fn = {
        "fixed":          lambda: fixed(text, **kwargs),
        "recursive":      lambda: recursive(text, **kwargs),
        "semantic":       lambda: semantic(text, **kwargs),
        "sliding_window": lambda: sliding_window(text, **kwargs),
        "section_aware":  lambda: section_aware(text, **kwargs),
    }.get(strategy)
    if fn is None:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {ALL_STRATEGIES}")
    return fn()
