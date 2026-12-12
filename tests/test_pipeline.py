import pytest

pytest.importorskip("faiss")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

from app.rag import NOT_FOUND, RAGPipeline  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402
from tests.helpers import FakeLLM, HashEmbedder, make_pdf  # noqa: E402

PAGES_A = [
    "Transformers use self attention to model long range dependencies in sequences.",
    "The BB84 protocol distributes quantum keys and monitors the quantum bit error rate.",
]
PAGES_B = ["Random forests average many decision trees to reduce variance."]


@pytest.fixture
def pipeline(tmp_path):
    store = VectorStore(tmp_path / "index", HashEmbedder())
    pipe = RAGPipeline(store=store, llm=FakeLLM(), top_k=3, min_score=0.1)
    make_pdf(tmp_path / "a.pdf", PAGES_A)
    make_pdf(tmp_path / "b.pdf", PAGES_B)
    pipe.ingest_pdf(tmp_path / "a.pdf")
    pipe.ingest_pdf(tmp_path / "b.pdf")
    return pipe


def test_ingest_lists_documents(pipeline):
    assert set(pipeline.list_documents()) == {"a.pdf", "b.pdf"}


def test_citation_points_to_correct_page(pipeline):
    res = pipeline.ask("What does BB84 monitor? quantum bit error rate")
    top = res["retrieved"][0]
    assert top["document"] == "a.pdf" and top["page"] == 2
    assert res["citations"] and res["citations"][0]["id"] == 1


def test_out_of_scope_returns_not_found(pipeline):
    res = pipeline.ask("zxqv blorptastic flimflam")
    assert res["answer"] == NOT_FOUND and res["citations"] == []


def test_document_filter(pipeline):
    hits = pipeline.retrieve("decision trees variance", documents=["a.pdf"])
    assert all(h["doc"] == "a.pdf" for h in hits)


def test_delete_document_and_persistence(pipeline, tmp_path):
    assert pipeline.delete_document("b.pdf") is True
    assert pipeline.delete_document("b.pdf") is False
    assert set(pipeline.list_documents()) == {"a.pdf"}
    reloaded = VectorStore(tmp_path / "index", HashEmbedder())
    assert set(reloaded.documents()) == {"a.pdf"}


def test_reupload_replaces(pipeline, tmp_path):
    before = pipeline.list_documents()["a.pdf"]
    pipeline.ingest_pdf(tmp_path / "a.pdf")
    assert pipeline.list_documents()["a.pdf"] == before
