from app.embeddings import EmbeddingModel
from app.vector_store import VectorStore
from app.query_expander import MockGenerativeModel
from app.config import TOP_K
import numpy as np

class Retriever:
    def __init__(self):
        self.embedder = EmbeddingModel()
        self.store = VectorStore(dimension=768)  # multi-qa-mpnet-base-dot-v1 = 768 dims
        self.expander = MockGenerativeModel()

    def ingest(self, chunks: list[str]):
        vectors = self.embedder.encode(chunks).astype(np.float32)
        self.store.add(vectors, chunks)

    def strategy_a(self, query: str) -> list[dict]:
        vec = self.embedder.encode([query]).astype(np.float32)
        return self.store.search(vec, TOP_K)

    def strategy_b(self, query: str) -> tuple[str, list[dict]]:
        expanded = self.expander.rewrite_query(query)
        vec = self.embedder.encode([expanded]).astype(np.float32)
        return expanded, self.store.search(vec, TOP_K)