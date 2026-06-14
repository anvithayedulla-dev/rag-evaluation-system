import os
from typing import Optional
from app.llm.base import LLMProvider


def _rag_prompt(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    return (
        "You are a precise answer engine. Use ONLY the context below to answer.\n"
        "If the answer is not in the context, say 'I don't have enough information.'\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
    )


class GroqProvider(LLMProvider):
    def __init__(self, name: str, model_id: str, api_key: str):
        self.name = name
        self.model_id = model_id
        self._api_key = api_key

    def generate(self, question, context_chunks, images_b64=None, temperature=0.1) -> str:
        from groq import Groq
        client = Groq(api_key=self._api_key)
        resp = client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": _rag_prompt(question, context_chunks)}],
            temperature=temperature,
            max_tokens=1024,
        )
        return resp.choices[0].message.content.strip()
