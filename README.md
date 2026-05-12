# Semantic RAG & Vector Search Assessment

This project implements a local context-aware retrieval pipeline for the Senior Gen AI Engineering assessment. It evaluates and compares two retrieval strategies using technical documentation focused on AI, LLMs, and Python.

---

# Retrieval Strategies

## Strategy A — Raw Vector Search
Traditional embedding-based similarity search using dense vector embeddings.

## Strategy B — AI-Enhanced Retrieval
Uses a mocked generative model to expand user queries into embedding-friendly technical language before performing vector search.

---

# Setup

## Create Virtual Environment

```powershell
python -m venv venv
```

## Install Dependencies

```powershell
venv\Scripts\pip install -r requirements.txt
```

---

# Running Tests

```powershell
venv\Scripts\python.exe -m pytest
```

---

# Running Benchmark

```powershell
venv\Scripts\python.exe -m app.benchmark
```

The benchmark generates:

- Structured JSON results:
  - `outputs/benchmark_results.json`

- Human-readable comparison report:
  - `retrieval_benchmark.md`

---

# Technical Configuration

## Embedding Model

### `multi-qa-mpnet-base-dot-v1`

To closely simulate Vertex AI's `textembedding-gecko` behavior, the project uses a 768-dimensional heavyweight embedding model optimized for semantic technical retrieval.

### Key Characteristics

- **Asymmetric Retrieval**
  - Optimized for matching short user queries against longer technical passages.

- **Dimensionality**
  - Uses **768 dimensions**, matching common production-grade embedding systems.

- **High Semantic Depth**
  - Better understanding of technical language and contextual relationships.

---

# Vector Store

## FAISS

The system uses:

```python
faiss.IndexFlatIP
```

### Similarity Metric

All document and query vectors are:

- L2-normalized before indexing/searching

This makes:

```text
Inner Product ≈ Cosine Similarity
```

Meaning retrieval focuses on semantic direction rather than vector magnitude.

---

# Model Tradeoffs

Real-world RAG systems balance semantic performance against latency and compute cost.

| Model | Size | Dimensions | Use Case |
|---|---|---|---|
| `all-MiniLM-L6-v2` | 80MB | 384 | Fast baseline; weaker technical understanding |
| `multi-qa-MiniLM-L6-cos-v1` | 80MB | 384 | Efficient semantic search |
| `multi-qa-mpnet-base-dot-v1` | 420MB | 768 | Selected model; strongest semantic depth |

---

# Query Expansion Strategy

Strategy B uses a **Multi-Perspective Expansion Map** to bridge the vocabulary gap between colloquial user queries and dense technical documentation.

## Enrichment

Sparse user queries are expanded with domain-specific terminology such as:

- GIL contention
- RAG grounding
- INT8 quantization
- embedding retrieval
- vector similarity
- semantic indexing

## Semantic Alignment

Expanded terminology shifts the query vector closer to the technical semantic subspace occupied by relevant documents, improving retrieval precision and recall.

---

# Benchmark Results

Benchmarking confirms that Strategy B consistently outperforms Strategy A.

## Improvements Observed

- Higher average cosine similarity scores
- Better retrieval precision for complex technical queries
- Reduced missing context
- Successful surfacing of documents missed by raw vector search

---

# Vertex AI Migration Path

This project is designed with a clear production migration strategy for Google Cloud.

## Embeddings

Replace local embeddings with:

```text
text-embedding-004
```

via Vertex AI.

## Vector Database

Deploy embeddings to:

```text
Vertex AI Vector Search (Matching Engine)
```

using the same 768-dimensional vector structure.

## Query Expansion

Replace the mocked expansion layer with:

```text
Gemini 1.5 Flash
```

to dynamically enrich queries before retrieval.

---

# Architecture Summary

```text
User Query
    ↓
Query Expansion (Strategy B)
    ↓
Embedding Generation
    ↓
FAISS Vector Search
    ↓
Semantic Retrieval
    ↓
Ranked Technical Context
```

---

# Key Takeaways

- Dense vector search works well for semantic retrieval.
- Query expansion significantly improves contextual recall.
- Technical embedding models outperform lightweight baselines for engineering documentation.
- The architecture cleanly maps to scalable production deployment on Vertex AI.

---
