from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash"
    LLM_PROVIDER: str = "gemini"
    OLLAMA_HOST: str = "http://ollama:11434"
    OLLAMA_MODEL: str = "phi3:mini"
    
    CHROMA_HOST: str = "chromadb"
    CHROMA_PORT: int = 8000
    
    TOP_K_DEFAULT: int = 15
    EMBED_BATCH_SIZE: int = 32
    EMBED_DEVICE: str = "cpu"
    
    LOG_LEVEL: str = "INFO"
    MAX_FILE_SIZE_MB: int = 50
    
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # LLM resilience: per-request timeout, and retries with exponential
    # backoff + jitter on 429 / 5xx / timeouts.
    LLM_TIMEOUT_S: float = 30.0
    LLM_MAX_ATTEMPTS: int = 4
    LLM_BACKOFF_BASE_S: float = 1.0
    LLM_BACKOFF_MAX_S: float = 20.0

    # Comma-separated API keys accepted in the X-API-Key header. Empty = auth
    # disabled (local development only; a warning is logged at startup).
    API_KEYS: str = ""
    # Per API key (or client IP when auth is off), per minute, per route group.
    RATE_LIMIT_QUERY_PER_MIN: int = 30
    RATE_LIMIT_INGEST_PER_MIN: int = 5

    @property
    def api_keys(self) -> set:
        return {k.strip() for k in self.API_KEYS.split(",") if k.strip()}

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
