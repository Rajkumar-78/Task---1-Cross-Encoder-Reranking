import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).resolve().parents[1] / "data" / "chunks.json"

class HybridRetriever:
    def __init__(self, chunks=None, embedder=None):
        self.chunks = chunks if chunks is not None else json.loads(DATA.read_text(encoding="utf-8"))
        self.texts = [c["text"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.lexical = self.vectorizer.fit_transform(self.texts)
        self.embedder = embedder
        self.dense = None
        if embedder is not None:
            self.dense = embedder.encode(self.texts, normalize_embeddings=True)

    def retrieve(self, query, top_k=50):
        lexical_scores = cosine_similarity(self.vectorizer.transform([query]), self.lexical)[0]
        if self.embedder is not None:
            q = self.embedder.encode([query], normalize_embeddings=True)[0]
            dense_scores = np.asarray(self.dense) @ np.asarray(q)
            scores = 0.5 * lexical_scores + 0.5 * dense_scores
        else:
            scores = lexical_scores
        order = np.argsort(scores)[::-1][:top_k]
        return [{"chunk": self.chunks[i], "score": float(scores[i])} for i in order]
