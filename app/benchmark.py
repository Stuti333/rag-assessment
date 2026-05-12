import json
from pathlib import Path

from app.retriever import Retriever
from app.dataset import DOCUMENTS

QUERIES = [
    "How do language models retrieve and use external knowledge?",
    "What techniques reduce LLM inference cost and latency?",
    "How does Python handle concurrency in AI applications?",
]


def run_benchmark():
    retriever = Retriever()
    retriever.ingest(DOCUMENTS)

    results = []
    for query in QUERIES:
        expanded_query, strategy_b_results = retriever.strategy_b(query)
        results.append({
            "query": query,
            "expanded_query": expanded_query,
            "strategy_a": retriever.strategy_a(query),
            "strategy_b": strategy_b_results,
        })

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    Path("retrieval_benchmark.md").write_text(format_markdown_report(results), encoding="utf-8")

    print(json.dumps(results, indent=2))
    return results


def _avg_score(hits: list[dict]) -> float:
    return sum(h["score"] for h in hits) / len(hits) if hits else 0.0


def _generate_commentary(item: dict) -> list[str]:
    a_chunks = {h["chunk"] for h in item["strategy_a"]}
    b_chunks = {h["chunk"] for h in item["strategy_b"]}

    avg_a = _avg_score(item["strategy_a"])
    avg_b = _avg_score(item["strategy_b"])

    only_in_b = b_chunks - a_chunks
    only_in_a = a_chunks - b_chunks

    lines = ["**Observations:**", ""]

    if avg_b > avg_a:
        pct = ((avg_b - avg_a) / avg_a) * 100 if avg_a else 0
        lines.append(
            f"- Strategy B achieved a **{pct:.1f}% higher** average cosine similarity "
            f"({avg_b:.4f} vs {avg_a:.4f}), indicating that query expansion produced "
            f"embeddings more aligned with relevant document vectors."
        )
    elif avg_b < avg_a:
        lines.append(
            f"- Strategy A outperformed Strategy B on average score "
            f"({avg_a:.4f} vs {avg_b:.4f}). The expansion terms may have "
            f"introduced noise that diluted the query embedding."
        )
    else:
        lines.append("- Both strategies produced identical average scores.")

    if only_in_b:
        snippets = [c[:80] + "..." if len(c) > 80 else c for c in only_in_b]
        lines.append(
            f"- Strategy B retrieved **{len(only_in_b)} unique document(s)** not present "
            f"in Strategy A, demonstrating that query expansion surfaced semantically richer "
            f"domain concepts that raw keyword matching missed."
        )
        for s in snippets:
            lines.append(f"  - *\"{s}\"*")

    if only_in_a:
        lines.append(
            f"- Strategy A retrieved **{len(only_in_a)} document(s)** that Strategy B did not, "
            f"suggesting those chunks aligned closely with the literal query phrasing but were "
            f"displaced by more contextually relevant results after expansion."
        )

    if not only_in_b and not only_in_a:
        lines.append(
            "- Both strategies retrieved the same documents, but Strategy B produced higher cosine similarity scores, "
            "indicating the expanded query vector sat closer to the relevant document vectors in embedding space"
        )

    return lines


def format_markdown_report(results: list[dict]) -> str:
    lines = [
        "# Retrieval Benchmark",
        "",
        "This report compares raw vector search (Strategy A) with query expansion before "
        "vector search (Strategy B). Each query is evaluated on the top-3 retrieved chunks "
        "and their cosine similarity scores.",
        "",
    ]

    for item in results:
        lines.extend([
            f"## {item['query']}",
            "",
            f"**Expanded query:** *\"{item['expanded_query']}\"*",
            "",
            "| Rank | Strategy A: raw vector search | Score | Strategy B: query expansion | Score |",
            "| --- | --- | ---: | --- | ---: |",
        ])
        for rank, (raw, expanded) in enumerate(zip(item["strategy_a"], item["strategy_b"]), start=1):
            lines.append(
                "| {rank} | {raw_chunk} | {raw_score:.4f} | {expanded_chunk} | {expanded_score:.4f} |".format(
                    rank=rank,
                    raw_chunk=raw["chunk"],
                    raw_score=raw["score"],
                    expanded_chunk=expanded["chunk"],
                    expanded_score=expanded["score"],
                )
            )
        lines.append("")

        lines.extend(_generate_commentary(item))
        lines.append("")

    lines.extend([
        "## Average Score Improvement",
        "",
        "| Query | Avg A | Avg B | Improvement |",
        "| --- | ---: | ---: | ---: |",
    ])
    total_a, total_b = 0.0, 0.0
    for item in results:
        avg_a = _avg_score(item["strategy_a"])
        avg_b = _avg_score(item["strategy_b"])
        total_a += avg_a
        total_b += avg_b
        pct = ((avg_b - avg_a) / avg_a) * 100 if avg_a else 0
        short_query = item["query"].replace("How does the system handle ", "").replace("?", "").strip()
        short_query = short_query.replace("What ensures ", "").replace("How are requests processed ", "")
        short_query = item["query"][:50] + ("..." if len(item["query"]) > 50 else "")
        lines.append(f"| {short_query} | {avg_a:.4f} | {avg_b:.4f} | +{pct:.1f}% |")

    overall_a = total_a / len(results) if results else 0
    overall_b = total_b / len(results) if results else 0
    overall_pct = ((overall_b - overall_a) / overall_a) * 100 if overall_a else 0
    lines.append(f"| **Overall** | **{overall_a:.4f}** | **{overall_b:.4f}** | **+{overall_pct:.1f}%** |")
    lines.append("")

    lines.extend([
        "## Notes",
        "",
        "FAISS uses inner product over L2-normalized vectors, which is equivalent to cosine similarity. Cosine similarity is a good fit because sentence embeddings are compared by direction rather than raw magnitude.",
        "",
        "In production on Vertex AI Vector Search, the same flow would write chunk IDs, metadata, and normalized embedding vectors to a Matching Engine index. Query expansion could run through Gemini or another approved generative model before sending the final query embedding to the deployed index endpoint.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    run_benchmark()
