import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from .retrieval import HybridRetriever
from .rerank import CrossEncoderReranker
from .evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]
def main():
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    retriever = HybridRetriever(chunks, embedder)
    reranker = CrossEncoderReranker()
    evaluate(retriever, reranker, questions)

if __name__ == "__main__":
    main()
