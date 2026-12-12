"""Benchmark DocuMind with RAGAS (faithfulness + answer relevancy).

Usage:
    pip install -r requirements-eval.txt
    # put PDFs in data/papers/ and write your questions in eval/questions.json
    python eval/run_ragas.py                          # default chunk size / top-k
    python eval/run_ragas.py --chunk-size 600 --top-k 4
    python eval/run_ragas.py --sweep                  # grid over chunk size x top-k

Results are written to eval/results/ as JSON.
RAGAS' API changes between releases - if an import fails, check your ragas version
against requirements-eval.txt.
"""
import argparse
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.rag import NOT_FOUND, RAGPipeline  # noqa: E402
from app.vector_store import SentenceTransformerEmbedder, VectorStore  # noqa: E402

SWEEP_CHUNK_SIZES = [400, 800, 1200]
SWEEP_TOP_KS = [3, 5, 8]


def build_pipeline(chunk_size: int, top_k: int, index_dir: Path) -> RAGPipeline:
    store = VectorStore(index_dir, SentenceTransformerEmbedder(config.EMBEDDING_MODEL))
    pipe = RAGPipeline(
        store=store,
        top_k=top_k,
        chunk_size=chunk_size,
        chunk_overlap=min(config.CHUNK_OVERLAP, chunk_size // 4),
    )
    pdfs = sorted(config.PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {config.PAPERS_DIR}. Add some papers first.")
    for pdf in pdfs:
        pipe.ingest_pdf(pdf)
    return pipe


def run_once(questions, chunk_size, top_k):
    from datasets import Dataset  # noqa: F401  (ragas needs it installed)
    from langchain_anthropic import ChatAnthropic
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, faithfulness

    tmp = Path(tempfile.mkdtemp(prefix="documind_eval_"))
    try:
        pipe = build_pipeline(chunk_size, top_k, tmp)
        rows, refusals = [], 0
        for q in questions:
            res = pipe.ask(q["question"])
            if res["answer"] == NOT_FOUND:
                refusals += 1
                continue  # RAGAS can't score a refusal; count it separately
            rows.append(
                {
                    "user_input": q["question"],
                    "retrieved_contexts": [c["text"] for c in res["retrieved"]],
                    "response": res["answer"],
                    "reference": q.get("ground_truth", ""),
                }
            )
        if not rows:
            return {"chunk_size": chunk_size, "top_k": top_k, "scored": 0, "refusals": refusals}

        judge = LangchainLLMWrapper(ChatAnthropic(model=config.LLM_MODEL, temperature=0))
        emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL))
        result = evaluate(
            EvaluationDataset.from_list(rows),
            metrics=[faithfulness, answer_relevancy],
            llm=judge,
            embeddings=emb,
        )
        df = result.to_pandas()
        return {
            "chunk_size": chunk_size,
            "top_k": top_k,
            "scored": len(rows),
            "refusals": refusals,
            "faithfulness": float(df["faithfulness"].mean()),
            "answer_relevancy": float(df["answer_relevancy"].mean()),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--sweep", action="store_true", help="grid over chunk size x top-k")
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if any(q["question"].startswith("REPLACE ME") for q in questions):
        sys.exit("Edit eval/questions.json with real questions about your papers first.")
    if not config.ANTHROPIC_API_KEY:
        sys.exit("ANTHROPIC_API_KEY is required (answer generation + RAGAS judge).")

    grid = (
        list(itertools.product(SWEEP_CHUNK_SIZES, SWEEP_TOP_KS))
        if args.sweep
        else [(args.chunk_size, args.top_k)]
    )
    results = []
    for cs, k in grid:
        print(f"\n=== chunk_size={cs} top_k={k} ===")
        r = run_once(questions, cs, k)
        print(r)
        results.append(r)

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / ("sweep.json" if args.sweep else "latest.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")
    scored = [r for r in results if "faithfulness" in r]
    if scored:
        best = max(scored, key=lambda r: (r["faithfulness"], r["answer_relevancy"]))
        print(f"Best: chunk_size={best['chunk_size']} top_k={best['top_k']} "
              f"faithfulness={best['faithfulness']:.3f} answer_relevancy={best['answer_relevancy']:.3f}")


if __name__ == "__main__":
    main()
