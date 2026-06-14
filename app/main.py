"""FastAPI application entry point."""

import logging
import os
from contextlib import asynccontextmanager

import app.preload  # noqa: F401 — must be first; fixes torch/faiss load order on Apple Silicon

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.api.experiment_routes import router as exp_router
from app.db.session import init_db

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="RAG Evaluation & Failure Intelligence System",
    version="1.0.0",
    description=(
        "Compare 3 chunking strategies × 3 LLMs × 3 doc types. "
        "RAGAS evaluation with automatic failure classification."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(exp_router)


@app.get("/health")
def health():
    return {"status": "ok"}
