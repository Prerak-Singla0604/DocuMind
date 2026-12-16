from backend.core.config import settings
from backend.ingestion.chunker import chunk_document


def test_short_text_yields_single_chunk_with_context_header():
    chunks = chunk_document("Hybrid search combines BM25 and dense vectors.", "notes.md")

    assert len(chunks) == 1
    assert chunks[0].text.startswith("[Document: notes.md | Chunk: 1/1]\n")
    assert chunks[0].text.endswith("Hybrid search combines BM25 and dense vectors.")
    assert chunks[0].metadata == {"source": "notes.md", "chunk_index": 0, "chunk_type": "text"}


def test_long_text_is_split_within_chunk_size_and_indexed_in_order():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))

    chunks = chunk_document(text, "long.txt")

    assert len(chunks) > 1
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        body = c.text.split("\n", 1)[1]  # strip the contextual header
        assert len(body) <= settings.CHUNK_SIZE
        assert f"/{len(chunks)}]" in c.text.split("\n", 1)[0]


def test_page_markers_become_metadata_and_are_stripped_from_text():
    text = "\n[PAGE 3]\nThe reranker is a cross-encoder."

    (chunk,) = chunk_document(text, "paper.pdf")

    assert chunk.metadata["page_number"] == 3
    assert "Page: 3" in chunk.text
    assert "[PAGE" not in chunk.text


def test_chunk_spanning_pages_is_attributed_to_last_page_marker():
    text = "\n[PAGE 1]\nIntro.\n[PAGE 2]\nMethods."

    (chunk,) = chunk_document(text, "paper.pdf")

    assert chunk.metadata["page_number"] == 2


def test_empty_text_yields_no_chunks():
    assert chunk_document("", "empty.txt") == []
