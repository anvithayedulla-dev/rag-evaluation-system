import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def decode_tokens(tokens: list[int]) -> str:
    return _enc.decode(tokens)


def encode_tokens(text: str) -> list[int]:
    return _enc.encode(text)
