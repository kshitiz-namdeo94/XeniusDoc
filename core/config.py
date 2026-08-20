import os
from pathlib import Path
from typing import Optional, Dict, Any
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration and environment settings."""

    # Project Information
    PROJECT_NAME: str = "xeniusDoc: Production RAG Microservice"
    VERSION: str = "2.0.0"
    API_V1_PREFIX: str = "/api/v1"
    
    # Base Directories
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    QDRANT_STORAGE_PATH: str = str(BASE_DIR / "data" / "qdrant_db")
    FAISS_STORAGE_PATH: str = str(BASE_DIR / "data" / "faiss_index")
    DEFAULT_COLLECTION_NAME: str = "xeniusdoc_collection"

    # API Keys (Loaded from .env or environment)
    OPENAI_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_API: Optional[str] = None  # Backward compatibility alias
    QDRANT_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None

    # LLM & Embedding Model Defaults
    DEFAULT_PROVIDER: str = "gemini"  # "openai" or "gemini"
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    GEMINI_MODEL: str = "gemini-3.6-flash"
    GEMINI_EMBEDDING_MODEL: str = "models/gemini-embedding-001"

    # RAG Tuning Hyperparameters
    DEFAULT_CHUNK_SIZE: int = 1000
    DEFAULT_CHUNK_OVERLAP: int = 200
    DEFAULT_TOP_K: int = 4
    MAX_CONTEXT_TOKENS: int = 6000

    # Pricing Table (Per 1,000,000 tokens in USD)
    PRICING_TABLE: Dict[str, Dict[str, float]] = {
        "gpt-4o-mini": {
            "input_per_million": 0.15,
            "output_per_million": 0.60
        },
        "gpt-4o": {
            "input_per_million": 2.50,
            "output_per_million": 10.00
        },
        "text-embedding-3-small": {
            "input_per_million": 0.02,
            "output_per_million": 0.0
        },
        "gemini-3.6-flash": {
            "input_per_million": 0.075,
            "output_per_million": 0.30
        },
        "gemini-3.7-flash": {
            "input_per_million": 0.075,
            "output_per_million": 0.30
        },
        "gemini-1.5-flash": {
            "input_per_million": 0.075,
            "output_per_million": 0.30
        },
        "gemini-1.5-pro": {
            "input_per_million": 1.25,
            "output_per_million": 5.00
        },
        "models/gemini-embedding-001": {
            "input_per_million": 0.025,
            "output_per_million": 0.0
        },
        "gemini-embedding-001": {
            "input_per_million": 0.025,
            "output_per_million": 0.0
        },
        "models/embedding-001": {
            "input_per_million": 0.025,
            "output_per_million": 0.0
        },
        "embedding-001": {
            "input_per_million": 0.025,
            "output_per_million": 0.0
        },
        "models/text-embedding-004": {
            "input_per_million": 0.025,
            "output_per_million": 0.0
        },
        "text-embedding-004": {
            "input_per_million": 0.025,
            "output_per_million": 0.0
        }
    }

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def get_effective_gemini_key(self) -> Optional[str]:
        """Return GEMINI_API_KEY or fallback to legacy GEMINI_API."""
        key = self.GEMINI_API_KEY or self.GEMINI_API or os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API")
        if key:
            key = key.strip().strip("'\"")
        return key if key and key != "your_gemini_api_key_here" else None

    def get_effective_openai_key(self) -> Optional[str]:
        """Return OPENAI_API_KEY."""
        key = self.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
        if key:
            key = key.strip().strip("'\"")
        return key if key and key != "your_openai_api_key_here" else None

    def ensure_directories(self) -> None:
        """Ensure necessary data directories exist."""
        os.makedirs(self.DATA_DIR, exist_ok=True)
        os.makedirs(self.QDRANT_STORAGE_PATH, exist_ok=True)
        os.makedirs(self.FAISS_STORAGE_PATH, exist_ok=True)


settings = Settings()
settings.ensure_directories()
