import re
from app.chunking.base import count_tokens


_PARA_BREAK = re.compile(r"\n{2,}")
_MIN_TOKENS = 30
_MAX_TOKENS = 700


def semantic_split(text: str, max_size: int = _MAX_TOKENS) -> list[str]:
    """
    Paragraph-boundary split. Paragraphs smaller than MIN_TOKENS are
    merged with the next paragraph to avoid tiny isolated chunks.
    Paragraphs larger than max_size fall back to sentence splitting.
    """
    raw_paragraphs = [p.strip() for p in _PARA_BREAK.split(text) if p.strip()]
    merged = _merge_short(raw_paragraphs)
    result = []
    for para in merged:
        if count_tokens(para) <= max_size:
            result.append(para)
        else:
            result.extend(_sentence_split(para, max_size))
    return result


def _merge_short(paragraphs: list[str]) -> list[str]:
    out, buf = [], ""
    for p in paragraphs:
        if buf:
            candidate = buf + "\n\n" + p
            if count_tokens(candidate) <= _MAX_TOKENS:
                buf = candidate
                continue
            else:
                out.append(buf)
                buf = p
        else:
            if count_tokens(p) < _MIN_TOKENS:
                buf = p
            else:
                out.append(p)
    if buf:
        out.append(buf)
    return out


def _sentence_split(text: str, max_size: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sent in sentences:
        candidate = (current + " " + sent).strip()
        if count_tokens(candidate) <= max_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks
