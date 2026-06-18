from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str | None = None, required: bool = False) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        if required:
            print(f"FATAL: Missing required environment variable: {name}", file=sys.stderr)
            sys.exit(1)
        return default
    return value.strip()


def _bool_env(name: str, default: bool = False) -> bool:
    """Parse boolean environment variable."""
    value = os.getenv(name, "").lower()
    if value in ("true", "1", "yes", "on"):
        return True
    if value in ("false", "0", "no", "off"):
        return False
    return default


class Settings:
    # Environment
    ENVIRONMENT: str = _env("ENVIRONMENT", "development")  # type: ignore[assignment]
    DEBUG: bool = _bool_env("DEBUG", False)
    
    # PostgreSQL Direct Connection
    DB_HOST: str = _env("DB_HOST", "localhost")  # type: ignore[assignment]
    DB_PORT: int = int(_env("DB_PORT", "5433") or "5433")
    DB_NAME: str = _env("DB_NAME", "postgres")  # type: ignore[assignment]
    DB_USER: str = _env("DB_USER", "postgres")  # type: ignore[assignment]
    DB_PASSWORD: str = _env("DB_PASSWORD", "postgres")  # type: ignore[assignment]
    DB_SSL_MODE: str = _env("DB_SSL_MODE", "prefer")  # type: ignore[assignment]

    # Groq API
    GROQ_API_KEY: str = _env("GROQ_API_KEY", required=True)  # type: ignore[assignment]
    GROQ_BASE_URL: str = _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1")  # type: ignore[assignment]
    GROQ_MODEL: str = _env("GROQ_MODEL", "llama-3.3-70b-versatile")  # type: ignore[assignment]

    # Embeddings Model
    EMBEDDING_MODEL: str = _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # type: ignore[assignment]

    # Settings
    TOP_K: int = int(_env("TOP_K", "5") or "5")
    MAX_CONTEXT_CHARS: int = int(_env("MAX_CONTEXT_CHARS", "12000") or "12000")
    MAX_UPLOAD_MB: int = int(_env("MAX_UPLOAD_MB", "25") or "25")
    LLM_TIMEOUT: int = int(_env("LLM_TIMEOUT", "30") or "30")

    # API Security
    API_SECRET_KEY: str | None = _env("API_SECRET_KEY")
    
    # CORS
    CORS_ORIGINS: str = _env("CORS_ORIGINS", "*")  # type: ignore[assignment]
    
    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = int(_env("RATE_LIMIT_PER_MINUTE", "60") or "60")
    
    # Request/Response Limits
    MAX_REQUEST_SIZE: int = int(_env("MAX_REQUEST_SIZE", "10485760") or "10485760")  # 10MB default

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.lower() in ("production", "prod")

    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT.lower() in ("development", "dev")

    # Database connection string
    @property
    def DATABASE_URL(self) -> str:
        ssl_mode = self.DB_SSL_MODE
        if self.is_production:
            ssl_mode = "require"  # Force SSL in production
        return f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}?sslmode={ssl_mode}"


settings = Settings()
