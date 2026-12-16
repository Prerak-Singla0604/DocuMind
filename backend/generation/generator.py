"""Gemini access for the whole app.

Every Gemini call (answers, streaming, query rewrites, knowledge-graph triple
extraction, image description) goes through GeminiGenerator, so timeouts,
retries and rate-limit handling live in one place.
"""
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import structlog
import tenacity

from backend.core.config import settings

logger = structlog.get_logger()

NOT_FOUND = "Not found in documents."


class LLMError(Exception):
    """Base class for provider failures that callers may want to map to HTTP errors."""


class LLMRateLimitError(LLMError):
    """The provider kept returning 429 after all retries."""

    retry_after_s = 60


class LLMUnavailableError(LLMError):
    """Timeouts, connection errors or 5xx responses after all retries."""


# --- Prompting shared by every provider ------------------------------------

def build_answer_prompt(query: str, chunks: List[Dict[str, Any]]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] Source: {c['metadata'].get('source', 'unknown')}\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    return f"""You are an expert internal assistant. Answer the user's question based strictly on the provided context blocks.
If the answer is not contained in the context, reply exactly with: "{NOT_FOUND}"
Do not hallucinate or use outside knowledge.
For every claim you make, you MUST cite the source using the inline format [N] where N is the context block number.
If the retrieved context contains a table, or if the user asks for a table, you MUST present your answer as a properly formatted Markdown table.

Context Blocks:
{context}

User Question:
{query}

Answer:"""


def extract_sources(answer: str, chunks: List[Dict[str, Any]]) -> List[str]:
    """Map inline [N] citations back to the source filenames of the cited chunks."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return sorted({chunks[n - 1]["metadata"].get("source", "unknown") for n in cited if 1 <= n <= len(chunks)})


class BaseGenerator:
    """Provider interface. Subclasses implement complete() and stream()."""

    def complete(self, prompt: str, image: Optional[Tuple[bytes, str]] = None) -> str:
        raise NotImplementedError

    def stream(self, prompt: str) -> Iterator[str]:
        raise NotImplementedError

    def ping(self) -> None:
        """Cheap reachability check for /health?deep=true; raises on failure."""
        raise NotImplementedError

    def generate(self, query: str, chunks: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
        """Grounded answer for `query` from `chunks`. Returns (answer, sources)."""
        if not chunks:
            return NOT_FOUND, []
        answer = self.complete(build_answer_prompt(query, chunks))
        return answer, extract_sources(answer, chunks)

    def generate_stream(self, query: str, chunks: List[Dict[str, Any]]) -> Iterator[str]:
        if not chunks:
            yield NOT_FOUND
            return
        yield from self.stream(build_answer_prompt(query, chunks))


# --- Gemini ------------------------------------------------------------------

def _is_retryable(exc: BaseException) -> bool:
    from google.genai import errors

    if isinstance(exc, errors.APIError):
        return exc.code == 429 or exc.code >= 500
    # Timeouts and dropped connections from the SDK's HTTP layer (httpx / httpx2).
    name = type(exc).__name__
    return name.endswith("Timeout") or name.endswith("TimeoutException") or name in {
        "ConnectError", "ReadError", "RemoteProtocolError", "ConnectionError",
    }


def _is_provider_error(exc: BaseException) -> bool:
    from google.genai import errors

    return isinstance(exc, errors.APIError) or _is_retryable(exc)


def _translate(exc: BaseException) -> LLMError:
    """Turn SDK/HTTP exceptions into the app's provider-agnostic errors."""
    from google.genai import errors

    if isinstance(exc, errors.APIError) and exc.code == 429:
        return LLMRateLimitError("Gemini rate limit exceeded")
    status = getattr(exc, "code", None)
    return LLMUnavailableError(f"Gemini unavailable: {type(exc).__name__}" + (f" ({status})" if status else ""))


def _log_retry(state: tenacity.RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    logger.warning(
        "gemini_retry",
        attempt=state.attempt_number,
        sleep_s=round(state.next_action.sleep, 2) if state.next_action else None,
        error=type(exc).__name__,
        status=getattr(exc, "code", None),
    )


class GeminiGenerator(BaseGenerator):
    def __init__(self, client=None):
        from google import genai
        from google.genai import types

        # The SDK's own retries are disabled so that tenacity below is the
        # single retry policy (no multiplied attempts, one place to log them).
        self.client = client or genai.Client(
            api_key=settings.GEMINI_API_KEY,
            http_options=types.HttpOptions(
                timeout=int(settings.LLM_TIMEOUT_S * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self.model = settings.GEMINI_MODEL
        self._retrying = tenacity.Retrying(
            retry=tenacity.retry_if_exception(_is_retryable),
            stop=tenacity.stop_after_attempt(settings.LLM_MAX_ATTEMPTS),
            # Exponential backoff with jitter: ~1s, 2s, 4s ... capped, so
            # concurrent callers hitting a 429 don't retry in lockstep.
            wait=tenacity.wait_random_exponential(multiplier=settings.LLM_BACKOFF_BASE_S, max=settings.LLM_BACKOFF_MAX_S),
            before_sleep=_log_retry,
            reraise=True,
        )

    def _call(self, fn, *args, **kwargs):
        try:
            return self._retrying(fn, *args, **kwargs)
        except Exception as exc:
            if _is_provider_error(exc):
                raise _translate(exc) from exc
            raise

    def complete(self, prompt: str, image: Optional[Tuple[bytes, str]] = None) -> str:
        contents: Any = prompt
        if image is not None:
            from google.genai import types

            data, mime_type = image
            contents = [prompt, types.Part.from_bytes(data=data, mime_type=mime_type)]
        response = self._call(self.client.models.generate_content, model=self.model, contents=contents)
        return response.text or ""

    def ping(self) -> None:
        # Model metadata lookup: verifies key + network without spending generation quota.
        try:
            self.client.models.get(model=self.model)
        except Exception as exc:
            raise _translate(exc) from exc

    def stream(self, prompt: str) -> Iterator[str]:
        """Stream tokens. Retries cover opening the stream and failures before
        the first token; once text has been sent to the client a retry would
        duplicate it, so later failures are raised as LLMError."""

        def open_stream():
            it = iter(self.client.models.generate_content_stream(model=self.model, contents=prompt))
            first = next(it, None)
            return first, it

        first, rest = self._call(open_stream)
        if first is not None and first.text:
            yield first.text
        try:
            for chunk in rest:
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            if _is_provider_error(exc):
                raise _translate(exc) from exc
            raise
