from app.chunking.base import encode_tokens, decode_tokens


def sliding_window_split(text: str, size: int = 256, stride: int = 128) -> list[str]:
    """
    Dense overlapping windows. Stride < size means consecutive chunks
    share (size - stride) tokens. Maximises recall at the cost of a
    larger index (~2× for stride=size/2). Best for short factual answers
    buried anywhere in the document.
    """
    tokens = encode_tokens(text)
    chunks = []
    for i in range(0, len(tokens), stride):
        window = tokens[i: i + size]
        if len(window) < 24:   # skip tiny tail
            break
        chunks.append(decode_tokens(window))
    return chunks
