from app.chunking.base import count_tokens

_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]


def recursive_split(text: str, size: int = 512, overlap: int = 50) -> list[str]:
    """
    Recursively split using decreasing separator granularity until
    every chunk fits within `size` tokens. Mirrors LangChain's
    RecursiveCharacterTextSplitter without the dependency.
    """
    chunks = _split(text, _SEPARATORS, size)
    if overlap == 0:
        return chunks
    return _add_overlap(chunks, overlap)


def _split(text: str, separators: list[str], size: int) -> list[str]:
    if count_tokens(text) <= size:
        return [text.strip()] if text.strip() else []

    sep = next((s for s in separators if s in text), "")
    parts = text.split(sep) if sep else list(text)

    chunks, current = [], ""
    for part in parts:
        candidate = (current + sep + part) if current else part
        if count_tokens(candidate) <= size:
            current = candidate
        else:
            if current.strip():
                if count_tokens(current) > size:
                    # recurse with next separator
                    chunks.extend(_split(current, separators[1:], size))
                else:
                    chunks.append(current.strip())
            current = part

    if current.strip():
        if count_tokens(current) > size:
            chunks.extend(_split(current, separators[1:], size))
        else:
            chunks.append(current.strip())

    return [c for c in chunks if c]


def _add_overlap(chunks: list[str], overlap_tokens: int) -> list[str]:
    from app.chunking.base import encode_tokens, decode_tokens
    result = []
    for i, chunk in enumerate(chunks):
        if i == 0:
            result.append(chunk)
            continue
        prev_tokens = encode_tokens(chunks[i - 1])[-overlap_tokens:]
        curr_tokens = encode_tokens(chunk)
        result.append(decode_tokens(prev_tokens + curr_tokens))
    return result
