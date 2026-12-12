"""FastAPI backend.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import List

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile

from . import config
from .rag import RAGPipeline
from .schemas import AskRequest, AskResponse, DocumentInfo, UploadResponse

app = FastAPI(title="DocuMind", description="RAG research assistant with cited answers", version="1.0.0")
_write_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    config.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    return RAGPipeline()


def _safe_name(filename: str) -> str:
    name = Path(filename or "").name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name)
    return name


@app.get("/health")
def health():
    return {"status": "ok", "llm": "anthropic" if config.ANTHROPIC_API_KEY else "extractive-fallback"}


@app.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...), pipeline: RAGPipeline = Depends(get_pipeline)):
    name = _safe_name(file.filename)
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    data = file.file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {config.MAX_UPLOAD_MB} MB limit.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File does not look like a valid PDF.")

    config.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.PAPERS_DIR / name
    with _write_lock:
        dest.write_bytes(data)
        try:
            result = pipeline.ingest_pdf(dest, name)
        except ValueError as e:
            dest.unlink(missing_ok=True)
            raise HTTPException(422, str(e))
        except Exception as e:  # corrupt / encrypted PDFs etc.
            dest.unlink(missing_ok=True)
            raise HTTPException(422, f"Could not process PDF: {e}")
    return result


@app.get("/documents", response_model=List[DocumentInfo])
def documents(pipeline: RAGPipeline = Depends(get_pipeline)):
    return [DocumentInfo(name=n, chunks=c) for n, c in sorted(pipeline.list_documents().items())]


@app.delete("/documents/{name}")
def delete_document(name: str, pipeline: RAGPipeline = Depends(get_pipeline)):
    with _write_lock:
        if not pipeline.delete_document(name):
            raise HTTPException(404, "Document not found.")
        (config.PAPERS_DIR / _safe_name(name)).unlink(missing_ok=True)
    return {"deleted": name}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
    if not pipeline.list_documents():
        raise HTTPException(409, "No documents indexed yet. Upload a PDF first.")
    try:
        return pipeline.ask(req.question, req.top_k, req.documents)
    except Exception as e:
        raise HTTPException(502, f"Answer generation failed: {e}")
