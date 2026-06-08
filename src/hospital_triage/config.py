from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # Groq LLM
    groq_api_key: str = Field(default="", env="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.3-70b-versatile", env="GROQ_MODEL")
    groq_fast_model: str = Field(default="llama-3.1-8b-instant", env="GROQ_FAST_MODEL")

    # ChromaDB
    chroma_persist_dir: str = Field(default="./chroma_db", env="CHROMA_PERSIST_DIR")
    chroma_medical_collection: str = Field(
        default="medical_knowledge", env="CHROMA_MEDICAL_COLLECTION"
    )
    chroma_patient_collection: str = Field(
        default="patient_history", env="CHROMA_PATIENT_COLLECTION"
    )

    # Embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", env="EMBEDDING_MODEL"
    )

    # RAG chunking
    chunk_size: int = Field(default=512, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, env="CHUNK_OVERLAP")
    rag_top_k: int = Field(default=5, env="RAG_TOP_K")

    # Triage thresholds
    confidence_threshold: float = Field(default=0.70, env="CONFIDENCE_THRESHOLD")

    # HuggingFace offline mode (use local cache, skip network checks)
    hf_hub_offline: str = Field(default="1", env="HF_HUB_OFFLINE")
    transformers_offline: str = Field(default="1", env="TRANSFORMERS_OFFLINE")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# Module-level convenience alias — loaded lazily on first access
settings = get_settings()
