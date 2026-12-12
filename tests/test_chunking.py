import pytest

from app.ingest import chunk_text, clean_text
from app.rag import parse_citations


def test_empty_text():
    assert chunk_text("   ") == []


def test_short_text_single_chunk():
    assert chunk_text("One sentence only.", 800, 100) == ["One sentence only."]


def test_chunks_respect_size_and_cover_text():
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(200))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 + 60 for c in chunks)
    joined = " ".join(chunks)
    assert "Sentence number 0 " in joined and "Sentence number 199 " in joined


def test_overlap_between_consecutive_chunks():
    text = " ".join(f"This is sentence {i}." for i in range(100))
    chunks = chunk_text(text, chunk_size=200, overlap=60)
    first_tail = chunks[0].split(". ")[-1]
    assert first_tail.rstrip(".") in chunks[1]


def test_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        chunk_text("x", 100, 100)


def test_hyphenation_rejoined():
    assert clean_text("infor-\nmation retrieval") == "information retrieval"


def test_parse_citations():
    assert parse_citations("A [2]. B [1][2]. C [9]. D [0].", 3) == [2, 1]
