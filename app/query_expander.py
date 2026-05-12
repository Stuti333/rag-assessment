class MockGenerativeModel:

    EXPANSION_MAP = {
        "external knowledge":   "RAG retrieval augmented generation vector search embeddings grounding",
        "inference cost":       "quantisation INT8 model compression latency optimisation fine-tuning",
        "concurrency":          "asyncio multiprocessing GIL parallel async await httpx threading",
    }

    def rewrite_query(self, query: str) -> str:
        expanded = query
        for keyword, expansion in self.EXPANSION_MAP.items():
            if keyword in query.lower():
                expanded += " " + expansion
        return expanded