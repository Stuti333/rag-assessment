class MockGenerativeModel:

    EXPANSION_MAP = {
        "external knowledge": (
            "retrieval augmented generation RAG semantic search dense retrieval "
            "grounding hallucinations parametric memory vector database"
        ),
        "inference cost": (
            "quantisation INT8 INT4 model compression inference latency "
            "precision formats calibration datasets weights reduction"
        ),
        "concurrency": (
            "asyncio httpx GIL Global Interpreter Lock multiprocessing "
            "CPU-bound workloads parallel processing async await"
        ),
        "scaling search": (
            "FAISS Facebook AI Similarity Search IVF HNSW indexing "
            "approximate nearest-neighbour high-dimensional vectors"
        ),
        "orchestration": (
            "LangChain LlamaIndex LLM pipelines prompt templating "
            "memory management tool calling retrieval chains"
        )
    }
    def rewrite_query(self, query: str) -> str:
        expanded = query
        for keyword, expansion in self.EXPANSION_MAP.items():
            if keyword in query.lower():
                expanded += " " + expansion
        return expanded