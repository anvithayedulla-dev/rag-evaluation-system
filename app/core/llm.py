"""
Unified LLM interface for Groq and Gemini.

Model roster and rationale:
- llama3-8b-8192 (Groq):   Small, fast, good for benchmarking baseline
- mixtral-8x7b-32768 (Groq): MoE architecture; stronger reasoning, 32k ctx
- gemini-2.0-flash (Google): Multimodal; receives base64 images for charts/tables

Groq uses OpenAI-compatible SDK. Gemini uses google-generativeai SDK.
We wrap both behind a common generate() interface so the evaluation loop
doesn't need to know which provider it's talking to.
"""

import base64
import logging
from typing import Optional

logger = logging.getLogger(__name__)

GROQ_MODELS = {
    "llama3-8b":     "llama-3.1-8b-instant",                      # fast, small
    "llama3-70b":    "llama-3.3-70b-versatile",                    # strong reasoning
    "llama4-scout":  "meta-llama/llama-4-scout-17b-16e-instruct",  # latest Llama 4
    "qwen3-32b":     "qwen/qwen3-32b",                             # Alibaba 32B
    "compound":      "groq/compound-mini",                         # Groq compound model
}

GEMINI_MODELS = {
    "gemini-flash": "gemini-2.5-flash",  # multimodal — reads charts/images
}

ALL_MODELS = list(GROQ_MODELS.keys()) + list(GEMINI_MODELS.keys())


def _build_rag_prompt(query: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    return (
        "You are a precise answer engine. Use ONLY the context below to answer the question. "
        "If the answer is not in the context, say 'I don't have enough information.'\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        "ANSWER:"
    )


def generate_groq(
    query: str,
    context_chunks: list[str],
    model_key: str,
    api_key: str,
    temperature: float = 0.1,
) -> str:
    """Generate answer using Groq API (Llama or Mixtral)."""
    from groq import Groq
    client = Groq(api_key=api_key)
    prompt = _build_rag_prompt(query, context_chunks)
    resp = client.chat.completions.create(
        model=GROQ_MODELS[model_key],
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=1024,
    )
    return resp.choices[0].message.content.strip()


def generate_gemini(
    query: str,
    context_chunks: list[str],
    api_key: str,
    images_b64: list[str] | None = None,
    temperature: float = 0.1,
) -> str:
    """
    Generate answer using Gemini 2.5 Flash (multimodal).

    images_b64: list of base64 PNG page screenshots — all pages are sent
    so Gemini can find the chart regardless of which page it's on.
    """
    import io
    import google.generativeai as genai
    from PIL import Image as PILImage

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")

    context = "\n\n---\n\n".join(context_chunks)

    if images_b64:
        prompt = (
            "You are a precise answer engine with vision capabilities.\n"
            f"{len(images_b64)} page image(s) from the document are attached.\n\n"
            "HOW TO READ THE CHART:\n"
            "- For BAR charts: read the height of each bar against the y-axis grid lines.\n"
            "- For LINE charts: find the specific year/point on the x-axis, trace up to the line, "
            "then read the value on the y-axis.\n"
            "- For TABLES: read the exact cell value at the row/column intersection.\n\n"
            "RULES:\n"
            "1. Give a DIRECT answer with the specific number/value — do NOT give step-by-step instructions.\n"
            "2. If the chart shows percentages, state the percentage (e.g. 'approximately 12%').\n"
            "3. If you cannot read a precise value, give your best estimate with a range (e.g. '10-12%').\n"
            "4. Never say 'I cannot determine' if the chart is visible — always give your best reading.\n\n"
            f"TEXT CONTEXT:\n{context}\n\n"
            f"QUESTION: {query}\n\n"
            "ANSWER (give the specific value directly):"
        )
        pil_images = []
        for b64 in images_b64:
            img_bytes = base64.b64decode(b64)
            pil_images.append(PILImage.open(io.BytesIO(img_bytes)).convert("RGB"))
        contents = [prompt] + pil_images
    else:
        contents = [_build_rag_prompt(query, context_chunks)]

    resp = model.generate_content(
        contents,
        generation_config=genai.types.GenerationConfig(
            temperature=temperature,
            max_output_tokens=1024,
        ),
    )
    return resp.text.strip()


def generate(
    query: str,
    context_chunks: list[str],
    model_key: str,
    groq_api_key: str = "",
    google_api_key: str = "",
    images_b64: list[str] | None = None,
) -> str:
    """Dispatch to the correct provider based on model_key."""
    if model_key in GROQ_MODELS:
        return generate_groq(query, context_chunks, model_key, groq_api_key)
    elif model_key in GEMINI_MODELS:
        return generate_gemini(query, context_chunks, google_api_key, images_b64)
    else:
        raise ValueError(f"Unknown model_key={model_key!r}. Choose from: {ALL_MODELS}")
