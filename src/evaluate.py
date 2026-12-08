import time

def rank_of_correct(results, correct_id):
    for rank, item in enumerate(results, start=1):
        if item["chunk"]["id"] == correct_id:
            return rank
    return None

def evaluate(retriever, reranker, questions, candidate_counts=(50, 20)):
    before_ranks, after_ranks = [], []
    latencies = {}
    for question in questions:
        candidates = retriever.retrieve(question["question"], top_k=max(candidate_counts))
        before_ranks.append(rank_of_correct(candidates, question["correct_chunk_id"]))
        reranked = reranker.rerank(question["question"], candidates, top_k=5)
        after_ranks.append(rank_of_correct(reranked, question["correct_chunk_id"]))
    print(f"Correct chunk average rank: {average(before_ranks)} -> {average(after_ranks)}")
    for count in candidate_counts:
        samples = []
        for q in questions:
            candidates = retriever.retrieve(q["question"], top_k=count)
            start = time.perf_counter()
            reranker.rerank(q["question"], candidates, top_k=5)
            samples.append((time.perf_counter() - start) * 1000)
        latencies[count] = sum(samples) / len(samples)
        print(f"Rerank latency for {count} candidates: {latencies[count]:.2f} ms")
    chosen = min(latencies, key=latencies.get)
    print(f"Latency-only choice: {chosen} candidates. Check rank quality before choosing production depth.")
    return before_ranks, after_ranks, latencies

def average(values):
    valid = [v for v in values if v is not None]
    return round(sum(valid) / len(valid), 2) if valid else "not found"
