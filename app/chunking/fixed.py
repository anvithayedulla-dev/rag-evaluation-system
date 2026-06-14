from app.chunking.base import encode_tokens, decode_tokens


def fixed_split(text: str, size: int = 512, overlap: int = 0) -> list[str]:
    """Token-level fixed-size split with optional overlap."""
    tokens = encode_tokens(text)
    step = size - overlap
    chunks = []
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i: i + size]
        if len(chunk_tokens) < 16:
            break
        chunks.append(decode_tokens(chunk_tokens))
    return chunks
