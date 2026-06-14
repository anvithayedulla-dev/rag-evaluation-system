"""
OCR extraction from images and page screenshots using pytesseract.

Why OCR for charts?
- Bar charts, pie charts, and figures embed data as pixels, not text.
- PyMuPDF's get_text() returns nothing for image-based charts.
- Tesseract OCR reads axis labels, tick values, legend text, and titles
  from the rendered image — giving the LLM enough context to answer
  questions about the chart.

Limitation: OCR reads TEXT in/around charts (labels, numbers on axes)
but cannot infer bar heights from pixels. For full chart understanding,
a vision LLM (Gemini Flash) is needed. OCR is the free fallback.
"""

import base64
import io
import logging

from PIL import Image

logger = logging.getLogger(__name__)


def ocr_image_b64(image_b64: str) -> str:
    """
    Run Tesseract OCR on a base64-encoded PNG image.
    Returns extracted text, or empty string if OCR fails/unavailable.
    """
    try:
        import pytesseract
    except ImportError:
        logger.warning("pytesseract not installed — skipping OCR")
        return ""

    try:
        img_bytes = base64.b64decode(image_b64)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Upscale small images for better OCR accuracy
        w, h = pil_img.size
        if w < 800:
            scale = 800 / w
            pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        text = pytesseract.image_to_string(pil_img, config="--psm 6")
        cleaned = " ".join(text.split())  # collapse whitespace
        return cleaned
    except Exception as e:
        logger.warning("OCR failed: %s", e)
        return ""
