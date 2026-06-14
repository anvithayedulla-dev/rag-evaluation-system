"""
Multimodal PDF extractor.

Design rationale:
- PyMuPDF handles text + image extraction because it exposes raw PDF objects
  (images, page pixmaps) without quality loss.
- pdfplumber is better at table detection because it uses char-level geometry
  to reconstruct rows/cols; PyMuPDF cannot do this.
- CLIP unifies text, tables, images, and screenshots in ONE vector space so
  a single FAISS index handles all modalities without dimension mismatch.
"""

import base64
import io
import logging
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import pdfplumber
from PIL import Image

from app.types import ExtractedChunk  # noqa: F401 — re-exported for callers

logger = logging.getLogger(__name__)


def _page_to_screenshot_b64(page: fitz.Page, zoom: float = 2.0) -> str:
    """Render full page at 2× zoom and return base64 PNG."""
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    return base64.b64encode(img_bytes).decode("utf-8")


def _image_to_b64(img_bytes: bytes) -> str:
    """Convert raw image bytes to base64 PNG."""
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_pdf(pdf_path: str | Path) -> list[ExtractedChunk]:
    """
    Extract all content from a PDF file.

    Per-page extraction order:
    1. Full-page screenshot (always captured, used as fallback context)
    2. Text blocks via PyMuPDF
    3. Tables via pdfplumber (markdown pipe format)
    4. Embedded images via PyMuPDF

    Returns a flat list of ExtractedChunk objects sorted by page then type.
    """
    pdf_path = str(pdf_path)
    chunks: list[ExtractedChunk] = []

    fitz_doc = fitz.open(pdf_path)
    plumber_doc = pdfplumber.open(pdf_path)

    try:
        for page_idx in range(len(fitz_doc)):
            fitz_page = fitz_doc[page_idx]
            plumber_page = plumber_doc.pages[page_idx]
            page_num = page_idx + 1

            # 1. Full-page screenshot — OCR extracts text from charts/figures
            #    that PyMuPDF cannot read (axis labels, bar values, legends)
            ss_b64 = _page_to_screenshot_b64(fitz_page)
            from app.parsing.ocr import ocr_image_b64
            ocr_text = ocr_image_b64(ss_b64)
            chunks.append(ExtractedChunk(
                chunk_id=f"{pdf_path}::p{page_num}::screenshot",
                doc_path=pdf_path,
                page_num=page_num,
                content_type="screenshot",
                text=ocr_text if ocr_text else None,  # OCR text makes it searchable
                image_b64=ss_b64,
                metadata={"source": pdf_path, "page": page_num, "has_ocr": bool(ocr_text)},
            ))

            # 2. Text — PyMuPDF text blocks preserve reading order better
            #    than raw character streams
            text = fitz_page.get_text("text").strip()
            if text:
                chunks.append(ExtractedChunk(
                    chunk_id=f"{pdf_path}::p{page_num}::text",
                    doc_path=pdf_path,
                    page_num=page_num,
                    content_type="text",
                    text=text,
                    image_b64=None,
                    metadata={"source": pdf_path, "page": page_num, "char_count": len(text)},
                ))

            # 3. Tables via pdfplumber — convert to markdown so the LLM
            #    receives structured rows rather than flattened text
            tables = plumber_page.extract_tables()
            for tbl_idx, table in enumerate(tables):
                if not table or not table[0]:
                    continue
                header = "| " + " | ".join(str(c or "") for c in table[0]) + " |"
                sep = "| " + " | ".join("---" for _ in table[0]) + " |"
                rows = [
                    "| " + " | ".join(str(c or "") for c in row) + " |"
                    for row in table[1:]
                ]
                md_table = "\n".join([header, sep] + rows)
                chunks.append(ExtractedChunk(
                    chunk_id=f"{pdf_path}::p{page_num}::table{tbl_idx}",
                    doc_path=pdf_path,
                    page_num=page_num,
                    content_type="table",
                    text=md_table,
                    image_b64=None,
                    metadata={"source": pdf_path, "page": page_num, "table_index": tbl_idx},
                ))

            # 4. Embedded images — raster figures, charts, logos
            for img_idx, img_info in enumerate(fitz_page.get_images(full=True)):
                xref = img_info[0]
                try:
                    img_dict = fitz_doc.extract_image(xref)
                    img_b64 = _image_to_b64(img_dict["image"])
                    chunks.append(ExtractedChunk(
                        chunk_id=f"{pdf_path}::p{page_num}::img{img_idx}",
                        doc_path=pdf_path,
                        page_num=page_num,
                        content_type="image",
                        text=None,
                        image_b64=img_b64,
                        metadata={"source": pdf_path, "page": page_num, "img_index": img_idx},
                    ))
                except Exception as e:
                    logger.warning("Failed to extract image xref=%s: %s", xref, e)

    finally:
        fitz_doc.close()
        plumber_doc.close()

    logger.info("Extracted %d chunks from %s", len(chunks), pdf_path)
    return chunks
