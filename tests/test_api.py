import pytest

pytest.importorskip("faiss")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app import config  # noqa: E402
from app.main import app, get_pipeline  # noqa: E402
from app.rag import RAGPipeline  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402
from tests.helpers import FakeLLM, HashEmbedder, make_pdf  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path / "papers")
    pipe = RAGPipeline(
        store=VectorStore(tmp_path / "index", HashEmbedder()), llm=FakeLLM(), min_score=0.1
    )
    app.dependency_overrides[get_pipeline] = lambda: pipe
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_full_flow(client, tmp_path):
    make_pdf(tmp_path / "p.pdf", ["Gradient boosting builds trees sequentially to fix residual errors."])
    pdf = (tmp_path / "p.pdf").read_bytes()

    assert client.post("/ask", json={"question": "what is boosting?"}).status_code == 409

    r = client.post("/upload", files={"file": ("p.pdf", pdf, "application/pdf")})
    assert r.status_code == 200 and r.json()["chunks"] >= 1

    assert client.get("/documents").json()[0]["name"] == "p.pdf"

    r = client.post("/ask", json={"question": "how does gradient boosting fix residual errors?"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"][0]["document"] == "p.pdf" and body["citations"][0]["page"] == 1

    assert client.delete("/documents/p.pdf").status_code == 200
    assert client.delete("/documents/p.pdf").status_code == 404


def test_rejects_non_pdf(client):
    r = client.post("/upload", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    r = client.post("/upload", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 400
