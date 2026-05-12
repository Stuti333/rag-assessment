from app.retriever import Retriever
from app.config import TOP_K

def test_retrieval_returns_top_k():
    r = Retriever()
    r.ingest(["Autoscaling handles traffic spikes.", "Caching reduces latency.", "Rate limiting protects services."])
    results = r.strategy_a("How does system scale?")
    assert len(results) == TOP_K

def test_results_have_score_and_chunk():
    r = Retriever()
    r.ingest(["Load balancing distributes requests."])
    results = r.strategy_a("load balancing")
    assert "score" in results[0]
    assert "chunk" in results[0]