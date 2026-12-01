# Vector Search Engine 2.0 — VectorLab

A local-first HNSW learning project with FastAPI backend and a dark React dashboard.

## Requirements
- macOS, Python 3.10+, Node.js 18+
- VS Code

## Start backend
From the project root:
```bash
source .venv/bin/activate
uvicorn vector_search.api:app --reload --port 8000
```
API docs: http://127.0.0.1:8000/docs

## Start dashboard (new terminal)
```bash
cd frontend
npm install
npm run dev
```
Dashboard: http://localhost:5173

## Test
```bash
pytest -q
```

## Benchmark the current live index from the dashboard
Open **Benchmarks** in the sidebar and click **Run benchmark**. The endpoint measures HNSW search latency and Recall@K against an independently computed exact squared-L2 top-K over the same vectors. Queries are deterministic, lightly perturbed copies of sampled indexed vectors. It reports average, P50, P95, P99 latency and sequential QPS. It does not claim to measure build time or concurrent throughput.

API: `POST /benchmarks/run` with `{"queries":50,"k":10,"ef_search":64,"seed":7}`. The `k` value must not exceed the number of indexed vectors.

## Build a separate synthetic benchmark from scratch
```bash
python scripts/benchmark.py --n 1000 --dim 128 --queries 100 --k 10
```
This reports index construction time as well as Recall@K, average/P50/P95/P99 query latency and sequential QPS. Start with 1,000 vectors. This educational Python HNSW implementation is not optimized for rapid construction at very large scale; increase dataset size gradually.

Optional FAISS HNSW comparison:
```bash
pip install -e ".[faiss]"
python scripts/benchmark.py --n 1000 --dim 128 --queries 100 --k 10 --faiss
```
The FAISS comparison uses `IndexHNSWFlat` with the same M, efConstruction and efSearch settings. Results are hardware- and workload-dependent; compare the metrics from your own machine.

## API contract
- `POST /vectors` accepts `{"items":[...]}`.
- `POST /search` accepts `{"vector":[...],"k":10,"ef_search":64}`.
- `GET /vectors/{item_id}` returns vector plus metadata.
- `GET /stats` returns live index statistics.
- `POST /benchmarks/run` runs the live-index benchmark.

Default dimension is 128. Existing data is loaded from `data/index.json`. Back up data before changing or migrating storage formats. The graph implementation is educational and intended for local experimentation, not a production database replacement.
