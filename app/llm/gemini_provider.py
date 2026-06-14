import base64
import io
from typing import Optional
from app.llm.base import LLMProvider


class GeminiProvider(LLMProvider):
    name = "gemini-flash"
    model_id = "gemini-2.5-flash"

    def __init__(self, api_key: str):
        self._api_key = api_key

    def generate(self, question, context_chunks, images_b64=None, temperature=0.1) -> str:
        import google.generativeai as genai
        from PIL import Image as PILImage

        genai.configure(api_key=self._api_key)
        model = genai.GenerativeModel(self.model_id)
        context = "\n\n---\n\n".join(context_chunks)

        if images_b64:
            prompt = (
                "You are a precise answer engine with vision capabilities.\n"
                f"{len(images_b64)} page image(s) attached.\n\n"
                "HOW TO READ CHARTS:\n"
                "- Bar charts: read bar height against y-axis grid lines.\n"
                "- Line charts: find the x-axis point, trace up to the line, read y-axis value.\n"
                "- Tables: read the exact cell at the row/column intersection.\n\n"
                "RULES:\n"
                "1. Give a DIRECT answer with the specific number/value.\n"
                "2. If percentages are shown, state the percentage.\n"
                "3. Never give step-by-step instructions — give the answer directly.\n\n"
                f"TEXT CONTEXT:\n{context}\n\nQUESTION: {question}\n\n"
                "ANSWER (specific value):"
            )
            pil_images = [
                PILImage.open(io.BytesIO(base64.b64decode(b))).convert("RGB")
                for b in images_b64
            ]
            contents = [prompt] + pil_images
        else:
            context_str = "\n\n---\n\n".join(context_chunks)
            contents = [
                "You are a precise answer engine. Use ONLY the context below.\n\n"
                f"CONTEXT:\n{context_str}\n\nQUESTION: {question}\n\nANSWER:"
            ]

        resp = model.generate_content(
            contents,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature, max_output_tokens=1024
            ),
        )
        return resp.text.strip()
