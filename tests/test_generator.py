"""GeminiGenerator resilience: retries with backoff, error translation, streaming."""
import pytest
from google.genai import errors

from backend.core.config import settings
from backend.generation.generator import (
    NOT_FOUND,
    GeminiGenerator,
    LLMRateLimitError,
    LLMUnavailableError,
    build_answer_prompt,
    extract_sources,
)


class ReadTimeout(Exception):
    """Same class name as httpx/httpx2's timeout, which is what the SDK raises."""


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "boom", "status": "X"}})


class Resp:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)  # exceptions to raise, or text to return
        self.calls = 0

    def _next(self):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def generate_content(self, model, contents):
        return Resp(self._next())

    def generate_content_stream(self, model, contents):
        return (Resp(t) for t in self._next())

    def get(self, model):
        return self._next()


class FakeClient:
    def __init__(self, outcomes):
        self.models = FakeModels(outcomes)


@pytest.fixture
def make_gen(monkeypatch):
    monkeypatch.setattr(settings, "LLM_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(settings, "LLM_BACKOFF_BASE_S", 0)
    monkeypatch.setattr(settings, "LLM_BACKOFF_MAX_S", 0)

    def make(outcomes):
        return GeminiGenerator(client=FakeClient(outcomes))

    return make


CHUNKS = [{"text": "RRF merges ranks.", "metadata": {"source": "a.md"}},
          {"text": "BM25 scores terms.", "metadata": {"source": "b.md"}}]


@pytest.mark.parametrize("transient", [api_error(429), api_error(503), ReadTimeout()])
def test_transient_errors_are_retried(make_gen, transient):
    gen = make_gen([transient, transient, "ok"])

    assert gen.complete("hi") == "ok"
    assert gen.client.models.calls == 3


def test_persistent_429_becomes_rate_limit_error(make_gen):
    gen = make_gen([api_error(429)] * 3)

    with pytest.raises(LLMRateLimitError):
        gen.complete("hi")
    assert gen.client.models.calls == 3


def test_persistent_timeout_becomes_unavailable_error(make_gen):
    gen = make_gen([ReadTimeout()] * 3)

    with pytest.raises(LLMUnavailableError):
        gen.complete("hi")


def test_client_errors_are_not_retried(make_gen):
    gen = make_gen([api_error(400), "never reached"])

    with pytest.raises(LLMUnavailableError, match="400"):
        gen.complete("hi")
    assert gen.client.models.calls == 1


def test_programming_errors_propagate_unchanged(make_gen):
    gen = make_gen([KeyError("bug")])

    with pytest.raises(KeyError):
        gen.complete("hi")


def test_stream_retries_failures_before_first_token(make_gen):
    gen = make_gen([api_error(429), ["Hello ", "world [1]."]])

    assert list(gen.stream("hi")) == ["Hello ", "world [1]."]
    assert gen.client.models.calls == 2


def test_stream_failure_after_first_token_is_not_retried(make_gen):
    def broken():
        yield Resp("partial ")
        raise ReadTimeout()

    class Models(FakeModels):
        def generate_content_stream(self, model, contents):
            self.calls += 1
            return broken()

    gen = make_gen([])
    gen.client.models = Models([])

    out = []
    with pytest.raises(LLMUnavailableError):
        for token in gen.stream("hi"):
            out.append(token)
    assert out == ["partial "]
    assert gen.client.models.calls == 1


def test_generate_returns_cited_sources(make_gen):
    gen = make_gen(["RRF merges [1], BM25 scores [2][2], bogus [9]."])

    answer, sources = gen.generate("how?", CHUNKS)

    assert sources == ["a.md", "b.md"]


def test_generate_without_chunks_skips_llm(make_gen):
    gen = make_gen([])

    assert gen.generate("how?", []) == (NOT_FOUND, [])
    assert list(gen.generate_stream("how?", [])) == [NOT_FOUND]
    assert gen.client.models.calls == 0


def test_ping_translates_errors(make_gen):
    with pytest.raises(LLMUnavailableError):
        make_gen([api_error(403)]).ping()


def test_prompt_numbers_context_blocks():
    prompt = build_answer_prompt("q?", CHUNKS)

    assert "[1] Source: a.md\nRRF merges ranks." in prompt
    assert "[2] Source: b.md\nBM25 scores terms." in prompt
    assert extract_sources("see [2]", CHUNKS) == ["b.md"]
