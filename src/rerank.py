class CrossEncoderReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", model=None):
        if model is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(model_name)
        self.model = model

    def rerank(self, query, candidates, top_k=5):
        pairs = [(query, item["chunk"]["text"]) for item in candidates]
        scores = self.model.predict(pairs)
        ranked = []
        for item, score in zip(candidates, scores):
            ranked.append({"chunk": item["chunk"], "score": float(score)})
        return sorted(ranked, key=lambda x: x["score"], reverse=True)[:top_k]
