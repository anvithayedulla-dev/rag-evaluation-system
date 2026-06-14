from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    groq_api_key: str = ""
    google_api_key: str = ""
    cohere_api_key: str = ""
    huggingface_token: str = ""

    database_url: str = "sqlite:///./data/rag_eval.db"
    log_level: str = "INFO"
    clip_model: str = "openai/clip-vit-base-patch32"

    fixed_chunk_size: int = 512
    fixed_chunk_overlap: int = 0
    overlap_chunk_size: int = 512
    overlap_chunk_overlap: int = 100
    text_chunk_size: int = 700
    text_chunk_overlap: int = 200

    top_k_faiss: int = 10
    top_k_bm25: int = 10
    top_k_rerank: int = 5

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
