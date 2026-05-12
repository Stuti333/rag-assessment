# Semantic RAG & Vector Search Assessment

This project implements a local context-aware retrieval pipeline for the Gen AI RAG/vector search assessment. It ingests technical paragraphs on AI, LLMs, and Python, embeds each paragraph, stores vectors in FAISS, and compares two retrieval strategies:

- Strategy A: raw query embedding search.
- Strategy B: query expansion followed by embedding search.

## Setup

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

## Run Tests

```powershell
venv\Scripts\python.exe -m pytest
```

## Run Benchmark

```powershell
venv\Scripts\python.exe -m app.benchmark
```

The benchmark writes structured JSON to `outputs/benchmark_results.json` and a submission-ready comparison report to `retrieval_benchmark.md`.

## Similarity Metric

The vector store uses FAISS `IndexFlatIP` with L2-normalized vectors. Inner product over normalized vectors is equivalent to cosine similarity, which is usually preferable for sentence embeddings because it compares semantic direction rather than vector magnitude.

## Model Tradeoffs

While this project uses a high-accuracy "Base" model, real-world RAG systems often balance performance vs. latency:

| Model | Size | Dimension | Use Case |
| :--- | :--- | :--- | :--- |
| **all-MiniLM-L6-v2** | 80MB | 384 | Generic baseline; trained for general sentence similarity. |
| **multi-qa-MiniLM-L6-cos-v1** | **80MB** | **384** | **Specialist Search (used here)**; fine-tuned specifically for finding answers in documentation. |
| **all-mpnet-base-v2** | 420MB | 768 | Heavyweight; maximum semantic depth but 5x larger/slower. |

## Key Results

Our benchmarking (detailed in `retrieval_benchmark.md`) shows that **Strategy B (Query Expansion)** significantly outperforms raw search:

- **Overall Accuracy Gain**: **+23.4%** average similarity improvement.
- **Precision Correction**: Fixed ranking errors in Query 2 (Quantisation) and Query 3 (Concurrency).
- **Semantic Surfacing**: Successfully retrieved contextually relevant technical chunks that raw keyword matching missed entirely.

## Similarity Metric

The vector store uses FAISS `IndexFlatIP` with L2-normalized vectors. Inner product over normalized vectors is equivalent to cosine similarity, which is usually preferable for sentence embeddings because it compares semantic direction rather than vector magnitude.

Euclidean distance penalises differences in vector magnitude, which can 
reflect sentence length rather than meaning. Cosine similarity avoids 
this by measuring only the angle between vectors.

## Vertex AI Vector Search Migration

For production on Google Cloud, the same document chunks would be embedded with Vertex AI `textembedding-gecko` or a newer approved embedding model, then written to a Vertex AI Vector Search index with stable chunk IDs and metadata. At query time, a generative model can rewrite or expand the user query, the expanded text can be embedded with the same model family, and the resulting vector can be sent to the deployed Matching Engine endpoint for nearest-neighbor retrieval.

## Retrieval Precision

Strategy B improved semantic precision by enriching sparse user queries with domain-specific AI and Python terminology before embedding generation. When a user asks a broad question like *"How do language models retrieve and use external knowledge?"*, the raw embedding (Strategy A) captures only the surface-level semantics of those words. Strategy B appends synonyms and related concepts — RAG, retrieval augmented generation, vector search, embeddings — which shifts the query embedding closer to the vector subspace occupied by genuinely relevant documents.

This approach addresses a well-known weakness of single-vector retrieval: short, colloquial queries often lack the lexical overlap needed for high cosine similarity with technical passages. By expanding the query before encoding, we effectively bridge the vocabulary gap without introducing a reranker or additional model inference at search time. The benchmark results show that Strategy B consistently achieves higher average cosine similarity scores and, in several cases, surfaces concepts (e.g., vector embeddings, quantisation) that Strategy A ranked lower or missed entirely.
