import asyncio
import json
import os
import sys
import types
from pathlib import Path

import pytest

import fake_backend
from backend import mcp_server

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "tests" / "run_server_with_fakes.py"


@pytest.fixture(autouse=True)
def fakes():
    fake_backend.install()
    yield
    fake_backend.uninstall()


# ---------------------------------------------------------------- search_documents

def test_search_formats_results():
    out = mcp_server.search_documents("refund policy", top_k=3)
    assert out["query"] == "refund policy"
    assert out["latency_ms"] == 12
    assert [r["rank"] for r in out["results"]] == [1, 2, 3]
    first = out["results"][0]
    assert first["source"] == "policy.pdf"
    assert first["page"] == 3
    assert first["score"] == 4.2
    assert first["truncated"] is False
    assert "page" not in out["results"][1]
    assert out["results"][2]["chunk_type"] == "graph"
    assert fake_backend.State.calls == [("hybrid_search", "refund policy", 3)]


def test_search_truncates_long_text_and_strips_query():
    out = mcp_server.search_documents("  shipping  ", top_k=2)
    assert out["query"] == "shipping"
    long = out["results"][1]
    assert long["truncated"] is True
    assert len(long["text"]) == mcp_server.MAX_TEXT_CHARS


def test_search_default_top_k_is_5():
    mcp_server.search_documents("anything")
    assert fake_backend.State.calls[0] == ("hybrid_search", "anything", 5)


def test_search_with_no_hits_returns_empty_list(monkeypatch):
    fusion = sys.modules["backend.retrieval.fusion"]
    monkeypatch.setattr(fusion, "hybrid_search", lambda q, k: {"chunks": [], "latency_ms": 1})
    out = mcp_server.search_documents("nothing matches")
    assert out["results"] == []


@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_search_rejects_bad_query(bad):
    with pytest.raises(mcp_server.ToolError):
        mcp_server.search_documents(bad)
    assert fake_backend.State.calls == []


def test_search_rejects_huge_query():
    with pytest.raises(mcp_server.ToolError):
        mcp_server.search_documents("a" * (mcp_server.MAX_QUERY_CHARS + 1))


@pytest.mark.parametrize("bad", [0, -1, 21, True, "5", 2.5, None])
def test_search_rejects_bad_top_k(bad):
    with pytest.raises(mcp_server.ToolError):
        mcp_server.search_documents("ok", top_k=bad)
    assert fake_backend.State.calls == []


@pytest.mark.parametrize("good", [1, 20])
def test_search_accepts_top_k_bounds(good):
    mcp_server.search_documents("ok", top_k=good)


# ----------------------------------------------------------------- ask_documents

def test_ask_returns_answer_sources_and_passages():
    out = mcp_server.ask_documents("How long do refunds take?", top_k=2)
    assert out["answer"] == "Refunds take 14 days [1]."
    assert out["sources"] == ["policy.pdf", "shipping.docx"]  # sorted
    assert out["attempts"] == 2
    assert out["final_query"] == "refund time"
    assert [p["rank"] for p in out["passages"]] == [1, 2]
    assert fake_backend.State.calls == [("agentic_query", "How long do refunds take?", 2)]


def test_ask_rejects_bad_input():
    with pytest.raises(mcp_server.ToolError):
        mcp_server.ask_documents("")
    with pytest.raises(mcp_server.ToolError):
        mcp_server.ask_documents("q", top_k=0)
    assert fake_backend.State.calls == []


# --------------------------------------------------------------- list_documents

def test_list_documents_dedupes_sorts_and_handles_missing_metadata():
    out = mcp_server.list_documents()
    assert out == {"documents": ["policy.pdf", "shipping.docx", "unknown"], "total": 3}
    assert fake_backend.State.calls == [("collection.get", ("metadatas",))]


def test_list_documents_empty_index(monkeypatch):
    dense = sys.modules["backend.retrieval.dense"]
    monkeypatch.setattr(dense.ChromaDBStore.get_instance().collection, "get", lambda include=None: {"metadatas": []})
    assert mcp_server.list_documents() == {"documents": [], "total": 0}


# ----------------------------------------------------------------- error handling

@pytest.mark.parametrize(
    "call",
    [
        lambda: mcp_server.search_documents("q"),
        lambda: mcp_server.ask_documents("q"),
        lambda: mcp_server.list_documents(),
    ],
)
def test_backend_failure_gives_short_error_without_leaking_detail(call, capsys):
    fake_backend.install(fail=True)
    with pytest.raises(mcp_server.ToolError) as info:
        call()
    message = str(info.value)
    assert fake_backend.SECRET not in message
    assert "failed" in message
    # the full detail is kept for the operator, on stderr only
    captured = capsys.readouterr()
    assert fake_backend.SECRET in captured.err
    assert captured.out == ""


# ------------------------------------------- regressions found against the real stack

@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf"), "n/a", True])
def test_non_finite_scores_become_null_so_json_stays_valid(monkeypatch, bad_score):
    # Seen for real: the cross-encoder returned NaN on macOS arm64, and a NaN in
    # the payload is not valid JSON, so strict clients reject the whole result.
    fusion = sys.modules["backend.retrieval.fusion"]
    chunk = dict(fake_backend.CHUNKS[0], rerank_score=bad_score)
    monkeypatch.setattr(fusion, "hybrid_search", lambda q, k: {"chunks": [chunk], "latency_ms": 1})
    out = mcp_server.search_documents("q")
    assert out["results"][0]["score"] is None
    json.dumps(out, allow_nan=False)  # raises if any NaN/Infinity slipped through


def test_finite_scores_are_kept_as_floats():
    assert mcp_server._finite_or_none(4.2) == 4.2
    assert mcp_server._finite_or_none(3) == 3.0
    assert mcp_server._finite_or_none(None) is None


class _Unauthenticated(Exception):
    pass


class _FakeRetryError(Exception):
    """Same shape as tenacity.RetryError: the real error is in last_attempt."""

    def __init__(self, inner):
        super().__init__("RetryError[<Future ...>]")
        self.last_attempt = types.SimpleNamespace(exception=lambda: inner)


def test_retry_wrapper_is_unwrapped_and_ask_hint_mentions_llm_key(monkeypatch, capsys):
    # Seen for real: an invalid GEMINI_API_KEY surfaced as "RetryError" with a
    # hint about ChromaDB only.
    agent = sys.modules["backend.retrieval.agent"]

    def failing(query, top_k=5):
        raise _FakeRetryError(_Unauthenticated(f"401 API key not valid {fake_backend.SECRET}"))

    monkeypatch.setattr(agent, "agentic_query", failing)
    with pytest.raises(mcp_server.ToolError) as info:
        mcp_server.ask_documents("q")
    message = str(info.value)
    assert "(_Unauthenticated)" in message
    assert "RetryError" not in message
    assert "GEMINI_API_KEY" in message
    assert fake_backend.SECRET not in message
    assert capsys.readouterr().out == ""


def test_root_cause_with_real_tenacity_retry_error():
    tenacity = pytest.importorskip("tenacity")

    @tenacity.retry(stop=tenacity.stop_after_attempt(2), wait=tenacity.wait_none())
    def always_fails():
        raise _Unauthenticated("401")

    with pytest.raises(tenacity.RetryError) as info:
        always_fails()
    assert isinstance(mcp_server._root_cause(info.value), _Unauthenticated)


def test_search_hint_still_points_at_chromadb():
    fake_backend.install(fail=True)
    with pytest.raises(mcp_server.ToolError) as info:
        mcp_server.search_documents("q")
    assert "(ConnectionError)" in str(info.value)
    assert "ChromaDB" in str(info.value)


# ------------------------------------------------------------------ startup helpers

def test_route_logs_to_stderr_configures_structlog(monkeypatch):
    seen = {}
    fake = types.ModuleType("structlog")
    fake.PrintLoggerFactory = lambda file=None: ("factory", file)
    fake.configure = lambda **kw: seen.update(kw)
    monkeypatch.setitem(sys.modules, "structlog", fake)
    mcp_server._route_logs_to_stderr()
    assert seen["logger_factory"] == ("factory", sys.stderr)


def test_route_logs_to_stderr_without_structlog_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "structlog", None)  # makes `import structlog` raise ImportError
    mcp_server._route_logs_to_stderr()


def test_main_runs_over_stdio_from_repo_root(monkeypatch, tmp_path):
    started = {}
    monkeypatch.setattr(mcp_server.mcp, "run", lambda transport: started.update(transport=transport, cwd=os.getcwd()))
    monkeypatch.chdir(tmp_path)
    mcp_server.main()
    assert started == {"transport": "stdio", "cwd": str(ROOT)}
    monkeypatch.chdir(ROOT)


def test_repo_root_is_importable_path():
    assert str(ROOT) in sys.path


# -------------------------------------------- end to end over a real stdio session

def _run_session(env_extra, scenario):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(RUNNER)],
            env={**os.environ, "PYTHONPATH": str(ROOT), **env_extra},
            cwd="/tmp",  # prove it does not depend on the launch directory
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await scenario(session)

    return asyncio.run(asyncio.wait_for(go(), timeout=60))


def _is_error(result):
    return bool(getattr(result, "isError", None) or getattr(result, "is_error", None))


def _payload(result):
    assert result.content, "empty tool result"
    return json.loads(result.content[0].text)


def test_stdio_lists_three_read_only_tools():
    async def scenario(session):
        return await session.list_tools()

    tools = _run_session({}, scenario).tools
    assert sorted(t.name for t in tools) == ["ask_documents", "list_documents", "search_documents"]
    for tool in tools:
        assert tool.description
        wire = tool.annotations.model_dump(by_alias=True, exclude_none=True)
        assert wire["readOnlyHint"] is True
        assert wire["destructiveHint"] is False
    props = {t.name: t.model_dump(by_alias=True)["inputSchema"]["properties"] for t in tools}
    assert set(props["search_documents"]) == {"query", "top_k"}
    assert set(props["list_documents"]) == set()


def test_stdio_tools_return_real_results():
    async def scenario(session):
        search = await session.call_tool("search_documents", {"query": "refunds", "top_k": 2})
        ask = await session.call_tool("ask_documents", {"query": "refund time?"})
        docs = await session.call_tool("list_documents", {})
        return search, ask, docs

    search, ask, docs = _run_session({}, scenario)
    assert not _is_error(search) and not _is_error(ask) and not _is_error(docs)
    assert _payload(search)["results"][0]["source"] == "policy.pdf"
    assert len(_payload(search)["results"]) == 2
    assert _payload(ask)["answer"] == "Refunds take 14 days [1]."
    assert _payload(docs)["total"] == 3


def test_stdio_bad_arguments_are_reported_as_tool_errors():
    async def scenario(session):
        empty = await session.call_tool("search_documents", {"query": "   "})
        too_big = await session.call_tool("search_documents", {"query": "x", "top_k": 99})
        wrong_type = await session.call_tool("search_documents", {"query": "x", "top_k": "many"})
        return empty, too_big, wrong_type

    for result in _run_session({}, scenario):
        assert _is_error(result)
    # the model is told why, not just that something went wrong
    empty, too_big, _ = _run_session({}, scenario)
    assert "non-empty" in empty.content[0].text
    assert "between 1 and 20" in too_big.content[0].text


def test_stdio_backend_failure_does_not_leak_secrets_and_server_survives():
    async def scenario(session):
        failed = await session.call_tool("search_documents", {"query": "x"})
        again = await session.call_tool("list_documents", {})
        return failed, again

    failed, again = _run_session({"FAKE_MODE": "fail"}, scenario)
    assert _is_error(failed) and _is_error(again)
    assert "search_documents failed" in failed.content[0].text
    assert fake_backend.SECRET not in failed.content[0].text
    assert fake_backend.SECRET not in again.content[0].text
