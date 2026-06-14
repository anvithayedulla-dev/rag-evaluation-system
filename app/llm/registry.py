import os
from app.llm.base import LLMProvider

_GROQ_MODELS = {
    "llama3-8b":    "llama-3.1-8b-instant",
    "llama3-70b":   "llama-3.3-70b-versatile",
    "llama4-scout": "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen3-32b":    "qwen/qwen3-32b",
    "compound":     "groq/compound-mini",
}

ALL_MODELS = list(_GROQ_MODELS.keys()) + ["gemini-flash"]

_instances: dict[str, LLMProvider] = {}


def get_provider(name: str) -> LLMProvider:
    if name in _instances:
        return _instances[name]

    from dotenv import load_dotenv
    load_dotenv()

    if name in _GROQ_MODELS:
        from app.llm.groq_provider import GroqProvider
        p = GroqProvider(name, _GROQ_MODELS[name], os.getenv("GROQ_API_KEY", ""))
    elif name == "gemini-flash":
        from app.llm.gemini_provider import GeminiProvider
        p = GeminiProvider(os.getenv("GOOGLE_API_KEY", ""))
    else:
        raise ValueError(f"Unknown model '{name}'. Available: {ALL_MODELS}")

    _instances[name] = p
    return p
