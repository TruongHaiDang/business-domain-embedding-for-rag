"""Full-corpus ranking metrics and synchronized inference measurements."""

from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np

from .retrieval import document_vectors, search
from .utils import METRICS, write_json, write_records


def metrics(ranked: list[str], positives: list[str]) -> dict:
    relevant = set(positives)
    hits = [i for i, doc in enumerate(ranked[:10], 1) if doc in relevant]
    result = {}
    for k in (1, 3, 5, 10):
        ranks = [r for r in hits if r <= k]
        result[f"precision@{k}"] = len(ranks) / k
        result[f"recall@{k}"] = len(ranks) / len(relevant)
        result[f"hitrate@{k}"] = float(bool(ranks))
        ideal = sum(1 / log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
        result[f"ndcg@{k}"] = sum(1 / log2(i + 1) for i in ranks) / ideal
    result["mrr@10"] = 1 / hits[0] if hits else 0.0
    result["map@10"] = sum(n / r for n, r in enumerate(hits, 1)) / min(len(relevant), 10)
    return result


def benchmark(encoder, queries: list[str], texts: list[str]) -> tuple:
    sample = queries[:100]
    for _ in range(2):
        encoder.encode(sample[:1], True)
        encoder.encode(texts[: encoder.batch_size])
    encoder.sync()
    start = perf_counter()
    for query in sample:
        encoder.encode([query], True)
        encoder.sync()
    latency = (perf_counter() - start) * 1000 / len(sample)
    start = perf_counter()
    vectors = encoder.encode(texts)
    encoder.sync()
    throughput = len(texts) / (perf_counter() - start)
    return vectors, {"query_latency_ms": latency, "documents_per_second": throughput}


def evaluate(encoder, data, split: str, args, output: Path | None = None) -> tuple:
    docs = list(data.corpus.values())
    rows = data.splits[split]
    queries = [q["query"] for q in rows]
    summary = {}
    if output:
        dv, timing = benchmark(encoder, queries, [d["text"] for d in docs])
        summary = encoder.info() | timing
    else:
        dv = document_vectors(encoder, docs)
    qv = encoder.encode(queries, True)
    lookup = {key: i for i, key in enumerate(data.corpus)}
    refs = [{lookup[key] for key in q["positives"]} for q in rows]
    results = []
    ranking = search(
        qv,
        dv,
        max(10, getattr(args, "top_k", 10)),
        args.chunk_size,
        args.batch_size,
        refs,
        device=args.device,
    )
    for q, (indices, scores, rank) in zip(rows, ranking, strict=True):
        retrieved = [docs[i]["id"] for i in indices]
        results.append(
            dict(
                id=q["id"],
                query=q["query"],
                positives=q["positives"],
                retrieved=retrieved,
                scores=scores,
                first_relevant_rank=rank,
                metrics=metrics(retrieved, q["positives"]),
            )
        )
    summary.update({key: float(np.mean([r["metrics"][key] for r in results])) for key in METRICS})
    if output:
        from .visualizer import metric_plot

        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "metrics.json", summary)
        write_records(output / "results.csv", [summary])
        write_records(output / "per_query_results.jsonl", results)
        write_records(output / "failed_queries.jsonl", [r for r in results if r["first_relevant_rank"] > 10])
        metric_plot(summary, output / "retrieval_metrics.png")
    return summary, results, qv, dv
