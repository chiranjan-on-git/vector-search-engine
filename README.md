# Vector Search Engine

A hands-on vector search project for building, querying, and benchmarking an approximate nearest-neighbour (ANN) index based on **HNSW** (Hierarchical Navigable Small World) graphs.

The project currently includes a Python package, a benchmark runner, and a frontend. The benchmark compares approximate search against an exact NumPy squared-L2 baseline so that retrieval quality and query performance can be measured together.

> **Project status:** experimental / actively developing. The measurements below are from local benchmark runs and should be treated as machine- and workload-specific, not as universal performance claims.

## What it does

- Stores fixed-dimensional vectors with IDs and metadata.
- Builds an HNSW-style approximate nearest-neighbour index.
- Searches for the `k` nearest vectors to a query.
- Exposes an HTTP API documented with Swagger UI.
- Benchmarks approximate results against exact NumPy squared-L2 top-k search.
- Reports recall, latency percentiles, throughput, and index build time.

## Current benchmark snapshot

Latest confirmed run:

```bash
python scripts/benchmark.py \
  --n 10000 \
  --dim 128 \
  --queries 200 \
  --k 10 \
  --m 24 \
  --ef-construction 200 \
  --ef-search 128
```

Result:

| Metric | Result |
|---|---:|
| Dataset size | 10,000 vectors |
| Vector dimension | 128 |
| Queries | 200 |
| Top-k | 10 |
| HNSW `M` | 24 |
| `ef_construction` | 200 |
| `ef_search` | 128 |
| Build time | 63,027.477 ms |
| Recall@10 | 90.30% |
| Average query latency | 2.4894 ms |
| P50 latency | 2.4902 ms |
| P95 latency | 2.5903 ms |
| P99 latency | 2.6267 ms |
| Throughput | 401.71 queries/sec |

The exact NumPy squared-L2 implementation is the benchmark baseline. See [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) for the running experiment record and caveats.

## Repository layout

The repository currently has these top-level areas:

```text
.
├── README.md
├── pyproject.toml
├── vector_search/          # Python package / search implementation
├── scripts/
│   └── benchmark.py        # Benchmark entry point
├── frontend/               # Frontend application
└── docs/
    ├── API.md
    ├── EXPERIMENT_LOG.md
    └── ROADMAP.md
```

Exact module names and frontend commands may evolve as the project develops.

## Setup (macOS)

Open the repository folder in VS Code, then use its integrated terminal.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Upgrade packaging tools
python -m pip install --upgrade pip

# 3. Install the project
python -m pip install -e .
```

If the project defines development extras in `pyproject.toml`, install those separately using the extra name declared there. Do not assume an extra exists unless it is listed in that file.

## Run a benchmark

From the repository root, with the virtual environment active:

```bash
python scripts/benchmark.py \
  --n 10000 \
  --dim 128 \
  --queries 200 \
  --k 10 \
  --m 24 \
  --ef-construction 200 \
  --ef-search 128
```

Change one parameter at a time when investigating its effect. For example, to test whether a more thoroughly constructed graph improves recall at the same query-time search effort:

```bash
python scripts/benchmark.py \
  --n 10000 \
  --dim 128 \
  --queries 200 \
  --k 10 \
  --m 24 \
  --ef-construction 400 \
  --ef-search 128
```

This is the next planned experiment, not a completed result.

## API

The local API has been observed in Swagger UI at:

- `GET /`
- `GET /health`
- `POST /vectors`
- `POST /search`
- `GET /vectors/{item_id}`

When the API server is running, open `http://127.0.0.1:8000/docs` to inspect the live request and response schemas. Use the exact request field names shown by the running application: the documented add-vectors request uses an `items` array. Each item contains an `id`, a `vector`, and optional metadata. The service currently expects vectors with **128 dimensions** in the observed configuration.

See [`docs/API.md`](docs/API.md) for request examples and known schema details.

## How to evaluate the index

The most important quality metric is **Recall@k**:

\[
\operatorname{Recall@k} =
\frac{1}{Q}\sum_{q=1}^{Q}
\frac{|A_q \cap E_q|}{k}
\]

where `A_q` is the approximate result set and `E_q` is the exact top-k result set for query `q`.

Also track:

- **Build time:** time required to construct the index.
- **P50 / P95 / P99 latency:** typical and tail query latency.
- **Throughput:** queries per second under the benchmark's measurement method.
- **Memory usage:** currently a recommended addition to the benchmark suite.
- **Dataset size and dimension:** results are not comparable if these differ.

A higher `ef_search` generally spends more work exploring the graph at query time. A higher `M` generally increases graph connectivity and memory/build cost. `ef_construction` affects the effort spent building the graph. The best settings depend on the workload.

## Reproducibility checklist

For every benchmark, record:

1. Git commit or code version.
2. Machine and Python version.
3. Dataset size, dimension, and generation method.
4. Query count and `k`.
5. `M`, `ef_construction`, and `ef_search`.
6. Build time, recall, latency percentiles, and QPS.
7. Whether the run was cold or warm, and whether other workloads were running.

Run multiple repetitions before drawing conclusions. Small query batches can make latency and throughput noisy.

## Current limitations / things to verify

- The benchmark snapshot is from one local run; repeat it to estimate variance.
- The API's vector dimension is 128 in the observed configuration. Confirm whether this is configurable in the current code.
- The Swagger screenshots show the API surface, but not every response schema in readable detail. The live `/docs` page is the source of truth.
- Do not compare results across different machines without recording hardware and software details.
- Index memory, persistence/reload, concurrent query behavior, and filtered search should be measured or documented before making production-readiness claims.

## Development direction

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the next milestones: benchmark reproducibility, memory profiling, Pareto analysis, graph inspection, and frontend experiment comparison.

## License

No license has been specified yet. Add a `LICENSE` file before distributing or accepting external contributions.
