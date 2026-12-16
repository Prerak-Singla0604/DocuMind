import structlog

from backend.core.config import settings
from backend.generation.generator import BaseGenerator

logger = structlog.get_logger()

_generator_cache = None


def get_generator() -> BaseGenerator:
    """Process-wide LLM client chosen by LLM_PROVIDER (gemini | ollama)."""
    global _generator_cache
    if _generator_cache is not None:
        return _generator_cache

    provider = settings.LLM_PROVIDER.lower()
    if provider == "ollama":
        from backend.generation.ollama_generator import OllamaGenerator

        _generator_cache = OllamaGenerator()
    else:
        if provider != "gemini":
            logger.warning("unknown_llm_provider", provider=provider, fallback="gemini")
        from backend.generation.generator import GeminiGenerator

        _generator_cache = GeminiGenerator()
    logger.info("llm_provider_selected", provider=type(_generator_cache).__name__)
    return _generator_cache
