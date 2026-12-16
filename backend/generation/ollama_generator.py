from typing import Iterator, Optional, Tuple

from backend.core.config import settings
from backend.generation.generator import BaseGenerator, LLMUnavailableError


class OllamaGenerator(BaseGenerator):
    """Local fallback via Ollama (e.g. Phi-3 mini). Text only: no image input."""

    def __init__(self):
        from ollama import Client

        self.client = Client(host=settings.OLLAMA_HOST, timeout=settings.LLM_TIMEOUT_S)
        self.model = settings.OLLAMA_MODEL

    def complete(self, prompt: str, image: Optional[Tuple[bytes, str]] = None) -> str:
        if image is not None:
            raise NotImplementedError("Image input is only supported with LLM_PROVIDER=gemini")
        try:
            response = self.client.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        except Exception as exc:
            raise LLMUnavailableError(f"Ollama unavailable: {type(exc).__name__}") from exc
        return response["message"]["content"]

    def ping(self) -> None:
        try:
            self.client.show(self.model)
        except Exception as exc:
            raise LLMUnavailableError(f"Ollama unavailable: {type(exc).__name__}") from exc

    def stream(self, prompt: str) -> Iterator[str]:
        try:
            for part in self.client.chat(model=self.model, messages=[{"role": "user", "content": prompt}], stream=True):
                if part["message"]["content"]:
                    yield part["message"]["content"]
        except Exception as exc:
            raise LLMUnavailableError(f"Ollama unavailable: {type(exc).__name__}") from exc
