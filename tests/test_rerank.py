from src.evaluate import rank_of_correct
from src.rerank import CrossEncoderReranker

class FakeModel:
    def predict(self, pairs):
        return [1.0 if "casual leaves" in text else 0.1 for _, text in pairs]

def test_reranker_puts_relevant_chunk_first():
    items = [{"chunk":{"id":"a","text":"other"}},{"chunk":{"id":"b","text":"12 casual leaves"}}]
    result = CrossEncoderReranker(model=FakeModel()).rerank("leave", items)
    assert result[0]["chunk"]["id"] == "b"

def test_rank_lookup():
    items = [{"chunk":{"id":"x"}},{"chunk":{"id":"y"}}]
    assert rank_of_correct(items, "y") == 2
