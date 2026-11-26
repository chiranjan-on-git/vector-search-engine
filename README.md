# Vector Search Engine

A small, runnable approximate-nearest-neighbor search service implementing **HNSW (Hierarchical Navigable Small World) from scratch** with NumPy. It includes vector + metadata storage, atomic disk persistence, a FastAPI REST API, tests, and a benchmark against an exact NumPy baseline. FAISS is an optional comparison dependency; it is not used by the HNSW implementation.

## What is implemented

- HNSW multi-layer graph, randomized levels, greedy upper-layer traversal, `ef` beam search, bidirectional links, bounded neighbor lists, and a diversity-based neighbor-selection heuristic.
- Squared Euclidean (L2) distance; input vectors are stored as `float32`.
- String IDs and arbitrary JSON-compatible metadata.
- Compressed `.npz` persistence with a temporary file + atomic replacement. Index graph, vectors, IDs, metadata, and RNG state are restored.
- FastAPI endpoints: health, batch insert, nearest-neighbor search, and fetch by ID.
- Exact brute-force search used as the ground-truth recall baseline.

**Scope:** this is an educational/small-service implementation, not a production database. It currently has no deletion, updates, sharding, authentication, or multi-process coordination. The index is single-writer; the in-process store uses a lock. Use one API worker because separate worker processes would each hold their own in-memory index.

## macOS + VS Code setup

1. Install Python 3.11 or 3.12 (Python 3.10+ is supported) and VS Code. In Terminal, check:

   ```bash
   python3 --version
   ```

2. Unzip this project, then open the **`vector-search-engine`** folder in VS Code (`File → Open Folder…`).
3. Open VS Code's integrated terminal (`Terminal → New Terminal`) and run:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -e ".[dev]"
   ```

4. In VS Code, install Microsoft's **Python** extension if prompted. Choose `.venv/bin/python` as the interpreter (`Cmd+Shift+P` → `Python: Select Interpreter`).
5. Run the tests:

   ```bash
   pytest -q
   ```

## Run the working demo

This builds 1,000 random 128-dimensional vectors, persists the index, reloads it, and runs a query:

```bash
vector-search demo
```

The saved file is `data/demo.npz`. Run `vector-search demo --count 5000 --dim 128` to increase the sample size.

## Start the REST API

```bash
uvicorn vector_search.api:app --reload
```

Open the interactive API docs at <http://127.0.0.1:8000/docs>.

### Example: insert vectors and search

The default API dimension is 128. The following Python snippet inserts 100 vectors and queries the first vector:

```python
import numpy as np
import requests

rng = np.random.default_rng(7)
vectors = rng.normal(size=(100, 128)).astype(float).tolist()
items = [
    {"id": f"doc-{i}", "vector": vector, "metadata": {"category": "demo", "row": i}}
    for i, vector in enumerate(vectors)
]
insert = requests.post("http://127.0.0.1:8000/vectors", json={"items": items})
insert.raise_for_status()

result = requests.post(
    "http://127.0.0.1:8000/search",
    json={"vector": vectors[0], "k": 5, "ef_search": 64},
)
result.raise_for_status()
print(result.json())
```

Install `requests` in the active environment if you use this snippet (`pip install requests`). The API also exposes `GET /health` and `GET /vectors/{item_id}`. The index is loaded at startup and saved on graceful shutdown to `data/vectors.npz` by default. Configure it with environment variables before starting Uvicorn:

```bash
export VECTOR_DIM=128
export VECTOR_STORE_PATH=data/vectors.npz
uvicorn vector_search.api:app --reload
```

The vector dimension must match `VECTOR_DIM` when creating a new store. When loading an existing store, its saved dimension is authoritative.

## Benchmark

Run the default 10,000-vector / 128-dimension benchmark:

```bash
python scripts/benchmark.py
```

Tune the search/build trade-off, for example:

```bash
python scripts/benchmark.py --count 10000 --dim 128 --queries 100 --k 10 --m 16 --ef-construction 200 --ef-search 100
```

The script reports build time, recall@k against exact NumPy top-k, and median/p95 query latency. With `--faiss`, it reports the same measurements for FAISS HNSW. Increase `ef_search` to generally improve recall at the cost of query time. `m` and `ef_construction` affect graph quality, memory, and build cost. Results depend on hardware, Python/NumPy versions, data distribution, and parameters; **the 90% recall@10 / 15 ms figure in the project brief is a target to measure, not a guaranteed result**.

Optional comparison against FAISS HNSW using the same dataset and search parameters (FAISS is not used by this project's own index):

```bash
pip install -e ".[faiss]"
python scripts/benchmark.py --faiss
```

## REST API reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Status, vector count, and dimension |
| `POST` | `/vectors` | Insert a batch of `{id, vector, metadata}` items |
| `POST` | `/search` | Search with `{vector, k, ef_search}` |
| `GET` | `/vectors/{item_id}` | Retrieve one vector and its metadata |

Example search body:

```json
{
  "vector": [0.1, 0.2, 0.3],
  "k": 10,
  "ef_search": 64
}
```

That example is illustrative only: its vector length must equal the index dimension (128 by default).
