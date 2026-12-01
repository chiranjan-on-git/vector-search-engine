"""Reproducible benchmark helpers for the current in-memory HNSW index."""
from __future__ import annotations
import time
import numpy as np


def percentile(values, p):
    return float(np.percentile(np.asarray(values, dtype=np.float64), p)) if values else 0.0


def benchmark_index(index, queries: int = 50, k: int = 10, ef_search: int = 64, seed: int = 7):
    """Compare HNSW results with exact squared-L2 rankings over the same index.

    Queries are deterministic, lightly perturbed copies of indexed vectors. The
    exact baseline is computed independently with NumPy and is not timed as HNSW.
    """
    if not index.vectors:
        raise ValueError("insert at least one vector before benchmarking")
    if queries < 1 or queries > 500:
        raise ValueError("queries must be between 1 and 500")
    if k < 1 or k > min(1000, len(index.vectors)):
        raise ValueError(f"k must be between 1 and {min(1000, len(index.vectors))}")
    if ef_search < 1 or ef_search > 10000:
        raise ValueError("ef_search must be between 1 and 10000")

    ids = list(index.vectors.keys())
    matrix = np.stack([index.vectors[x] for x in ids]).astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    count = min(queries, len(ids))
    selected = rng.choice(len(ids), size=count, replace=False)
    query_vectors = matrix[selected] + rng.normal(0.0, 0.01, size=(count, index.dim)).astype(np.float32)

    latencies = []
    recalls = []
    for q in query_vectors:
        exact_distances = np.sum((matrix - q) ** 2, axis=1)
        exact_positions = np.argpartition(exact_distances, k - 1)[:k]
        exact_ids = {ids[i] for i in exact_positions[np.argsort(exact_distances[exact_positions])]}

        started = time.perf_counter()
        approximate = index.search(q, k=k, ef_search=ef_search)
        latencies.append((time.perf_counter() - started) * 1000.0)
        approximate_ids = {item["id"] for item in approximate}
        recalls.append(len(exact_ids & approximate_ids) / k)

    total_seconds = sum(latencies) / 1000.0
    return {
        "dataset": {"vectors": len(ids), "dimension": index.dim},
        "configuration": {"algorithm": "HNSW", "m": index.m,
                           "ef_construction": index.ef_construction,
                           "ef_search": ef_search, "k": k, "queries": count},
        "metrics": {
            "recall_at_k": round(float(np.mean(recalls)), 6),
            "latency_avg_ms": round(float(np.mean(latencies)), 4),
            "latency_p50_ms": round(percentile(latencies, 50), 4),
            "latency_p95_ms": round(percentile(latencies, 95), 4),
            "latency_p99_ms": round(percentile(latencies, 99), 4),
            "throughput_qps": round(count / total_seconds, 2) if total_seconds else 0.0,
        },
        "methodology": "Recall is measured against exact squared-L2 top-k over the same indexed vectors. Queries are deterministic 0.01-noise perturbations of sampled indexed vectors. Latency measures HNSW search only; exact baseline time is excluded.",
    }
