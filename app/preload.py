"""
Force correct import order on Apple Silicon.

fitz (PyMuPDF) and faiss-cpu both link against BLAS/LAPACK.
When faiss loads its BLAS before PyTorch's, the two allocators
conflict and cause a segfault. Loading sentence-transformers
(PyTorch) before faiss resolves the conflict.

This module must be imported at the very top of main.py and
any CLI entry point before any other app imports.
"""

import fitz          # noqa: F401 — PyMuPDF, loads its BLAS first
import pdfplumber    # noqa: F401
from PIL import Image  # noqa: F401
from sentence_transformers import SentenceTransformer as _ST  # loads torch
_ST("all-MiniLM-L6-v2")   # warm up — also caches the model
import faiss         # noqa: F401 — now loads after torch, no conflict
