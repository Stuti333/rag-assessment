# Retrieval Benchmark

This report compares raw vector search (Strategy A) with query expansion before vector search (Strategy B). Each query is evaluated on the top-3 retrieved chunks and their cosine similarity scores.

## How do language models retrieve and use external knowledge?

**Expanded query:** *"How do language models retrieve and use external knowledge? retrieval augmented generation RAG semantic search dense retrieval grounding hallucinations parametric memory vector database"*

| Rank | Strategy A: raw vector search | Score | Strategy B: query expansion | Score |
| --- | --- | ---: | --- | ---: |
| 1 | Fine-tuning a pre-trained language model on a domain-specific dataset adapts its weights to specialised vocabulary and reasoning patterns, typically requiring far less compute than training from scratch. | 0.5388 | Retrieval-Augmented Generation (RAG) combines a dense retrieval step with a generative model, grounding responses in external knowledge and reducing hallucinations caused by relying solely on parametric memory. | 0.5509 |
| 2 | Transformer models use self-attention mechanisms to weigh the importance of each token in a sequence relative to all others, enabling parallel processing and long-range dependency capture without recurrence. | 0.4361 | Fine-tuning a pre-trained language model on a domain-specific dataset adapts its weights to specialised vocabulary and reasoning patterns, typically requiring far less compute than training from scratch. | 0.5043 |
| 3 | LangChain and LlamaIndex provide orchestration layers for building LLM pipelines, handling prompt templating, memory management, tool calling, and retrieval chains without rewriting boilerplate for each project. | 0.4157 | Transformer models use self-attention mechanisms to weigh the importance of each token in a sequence relative to all others, enabling parallel processing and long-range dependency capture without recurrence. | 0.4424 |

**Observations:**

- Strategy B achieved a **7.7% higher** average cosine similarity (0.4992 vs 0.4635), indicating that query expansion produced embeddings more aligned with relevant document vectors.
- Strategy B retrieved **1 unique document(s)** not present in Strategy A, demonstrating that query expansion surfaced semantically richer domain concepts that raw keyword matching missed.
  - *"Retrieval-Augmented Generation (RAG) combines a dense retrieval step with a gene..."*
- Strategy A retrieved **1 document(s)** that Strategy B did not, suggesting those chunks aligned closely with the literal query phrasing but were displaced by more contextually relevant results after expansion.

## What techniques reduce LLM inference cost and latency?

**Expanded query:** *"What techniques reduce LLM inference cost and latency? quantisation INT8 INT4 model compression inference latency precision formats calibration datasets weights reduction"*

| Rank | Strategy A: raw vector search | Score | Strategy B: query expansion | Score |
| --- | --- | ---: | --- | ---: |
| 1 | Prompt engineering techniques such as chain-of-thought, few-shot examples, and role assignment significantly influence output quality without modifying model weights, making them the fastest lever for improving LLM behaviour. | 0.6118 | Prompt engineering techniques such as chain-of-thought, few-shot examples, and role assignment significantly influence output quality without modifying model weights, making them the fastest lever for improving LLM behaviour. | 0.5940 |
| 2 | Python async frameworks like asyncio and httpx allow LLM applications to issue multiple API calls concurrently, reducing end-to-end latency in pipelines that fan out to several models or retrieval services simultaneously. | 0.5263 | Quantisation reduces model size and inference latency by representing weights in lower precision formats such as INT8 or INT4, with minimal accuracy loss when applied with calibration datasets. | 0.5462 |
| 3 | Quantisation reduces model size and inference latency by representing weights in lower precision formats such as INT8 or INT4, with minimal accuracy loss when applied with calibration datasets. | 0.4349 | Python async frameworks like asyncio and httpx allow LLM applications to issue multiple API calls concurrently, reducing end-to-end latency in pipelines that fan out to several models or retrieval services simultaneously. | 0.4766 |

**Observations:**

- Strategy B achieved a **2.8% higher** average cosine similarity (0.5389 vs 0.5243), indicating that query expansion produced embeddings more aligned with relevant document vectors.
- Both strategies retrieved the same documents, but Strategy B produced higher cosine similarity scores, indicating the expanded query vector sat closer to the relevant document vectors in embedding space

## How does Python handle concurrency in AI applications?

**Expanded query:** *"How does Python handle concurrency in AI applications? asyncio httpx GIL Global Interpreter Lock multiprocessing CPU-bound workloads parallel processing async await"*

| Rank | Strategy A: raw vector search | Score | Strategy B: query expansion | Score |
| --- | --- | ---: | --- | ---: |
| 1 | Python's GIL (Global Interpreter Lock) prevents true multi-threaded CPU parallelism, so CPU-bound ML workloads are typically offloaded to multiprocessing, C extensions, or GPU kernels via libraries like PyTorch. | 0.6787 | Python's GIL (Global Interpreter Lock) prevents true multi-threaded CPU parallelism, so CPU-bound ML workloads are typically offloaded to multiprocessing, C extensions, or GPU kernels via libraries like PyTorch. | 0.7663 |
| 2 | Python async frameworks like asyncio and httpx allow LLM applications to issue multiple API calls concurrently, reducing end-to-end latency in pipelines that fan out to several models or retrieval services simultaneously. | 0.5315 | Python async frameworks like asyncio and httpx allow LLM applications to issue multiple API calls concurrently, reducing end-to-end latency in pipelines that fan out to several models or retrieval services simultaneously. | 0.6175 |
| 3 | Transformer models use self-attention mechanisms to weigh the importance of each token in a sequence relative to all others, enabling parallel processing and long-range dependency capture without recurrence. | 0.4268 | Transformer models use self-attention mechanisms to weigh the importance of each token in a sequence relative to all others, enabling parallel processing and long-range dependency capture without recurrence. | 0.3947 |

**Observations:**

- Strategy B achieved a **8.6% higher** average cosine similarity (0.5928 vs 0.5457), indicating that query expansion produced embeddings more aligned with relevant document vectors.
- Both strategies retrieved the same documents, but Strategy B produced higher cosine similarity scores, indicating the expanded query vector sat closer to the relevant document vectors in embedding space

## Average Score Improvement

| Query | Avg A | Avg B | Improvement |
| --- | ---: | ---: | ---: |
| How do language models retrieve and use external k... | 0.4635 | 0.4992 | +7.7% |
| What techniques reduce LLM inference cost and late... | 0.5243 | 0.5389 | +2.8% |
| How does Python handle concurrency in AI applicati... | 0.5457 | 0.5928 | +8.6% |
| **Overall** | **0.5112** | **0.5437** | **+6.4%** |

## Notes

FAISS uses inner product over L2-normalized vectors, which is equivalent to cosine similarity. Cosine similarity is a good fit because sentence embeddings are compared by direction rather than raw magnitude.

In production on Vertex AI Vector Search, the same flow would write chunk IDs, metadata, and normalized embedding vectors to a Matching Engine index. Query expansion could run through Gemini or another approved generative model before sending the final query embedding to the deployed index endpoint.
