# DocuMind - RAG Research Assistant with Cited Answers

Upload research-paper PDFs, ask questions in plain English, and get answers that
**cite the exact passage (document + page) behind every claim**. If the papers don't
contain the answer, DocuMind says so instead of guessing.

**Stack:** Python - FastAPI - FAISS - Sentence-Transformers - LLM API (Anthropic) - Streamlit - RAGAS

## Architecture

```
PDF -> pypdf (per page) -> sentence-aware chunking -> MiniLM embeddings -> FAISS (cosine)
                                                                              |
question -> embed -> top-k passages -> similarity gate -> LLM (cite-only prompt) -> answer + [n] citations
```

| Piece | File |
|---|---|
| Extraction + chunking (page-aware) | `app/ingest.py` |
| FAISS store, persistence, delete | `app/vector_store.py` |
| Cite-only prompt + LLM call | `app/llm.py` |
| Pipeline (ingest / retrieve / answer / citation parsing) | `app/rag.py` |
| REST API | `app/main.py` |
| Chat UI | `ui/streamlit_app.py` |
| RAGAS benchmark + chunk/top-k sweep | `eval/run_ragas.py` |

### Anti-hallucination design
1. The prompt restricts the model to numbered passages and requires `[n]` citations.
2. A similarity gate (`MIN_SCORE`) returns "not found" without calling the LLM when retrieval is weak.
3. Citation numbers are parsed from the answer and validated against what was actually retrieved - invented numbers are dropped.
4. Chunks never cross page boundaries, so page citations are exact.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add your ANTHROPIC_API_KEY

uvicorn app.main:app --reload                          # terminal 1 -> http://localhost:8000/docs
streamlit run ui/streamlit_app.py                      # terminal 2 -> http://localhost:8501
```

No API key? The app still runs in extractive mode (returns top passages with citations), which is handy for testing retrieval.

### Docker
```bash
cp .env.example .env && docker compose up --build      # UI on :8501, API on :8000
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/upload` | multipart PDF -> indexed (re-upload replaces) |
| GET | `/documents` | list indexed papers |
| DELETE | `/documents/{name}` | remove a paper |
| POST | `/ask` | `{"question": "...", "top_k": 5, "documents": ["a.pdf"]}` |
| GET | `/health` | status |

## Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```
Tests use a hashing embedder + fake LLM, so no model download or API key is needed.

## Evaluation (RAGAS)
```bash
pip install -r requirements-eval.txt
# 1) put PDFs in data/papers/   2) write real questions in eval/questions.json
python eval/run_ragas.py                   # faithfulness + answer relevancy
python eval/run_ragas.py --sweep           # grid: chunk size {400,800,1200} x top-k {3,5,8}
```
The sweep prints the best (chunk size, top-k) by faithfulness, then relevancy. Questions the
system refuses are counted separately (`refusals`) since RAGAS can't score them. Include a few
out-of-scope questions to check refusal behaviour.

## Configuration
All via `.env` (see `.env.example`): `LLM_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_SCORE`, `MAX_UPLOAD_MB`.

## Known limitations / next steps
- Scanned PDFs need OCR (not included); they're rejected with a clear error.
- Two-column layouts can interleave text in pypdf; swap in PyMuPDF or GROBID for cleaner extraction.
- `IndexFlatIP` is exact search - fine up to ~100k chunks; move to IVF/HNSW beyond that.
- Add a cross-encoder reranker between retrieval and generation for higher precision.
