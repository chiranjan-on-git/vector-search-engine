# Vector Search Engine 2.0

A local-first HNSW learning project with FastAPI backend and a dark React dashboard.

## Requirements
- macOS, Python 3.10+, Node.js 18+
- VS Code

## Start backend
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn vector_search.api:app --reload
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

## Benchmark
```bash
python scripts/benchmark.py
python scripts/benchmark.py --n 10000 --dim 128 --queries 100 --k 10
```

## Important compatibility note
The API preserves the earlier contract: `POST /vectors` accepts `{"items":[...]}`, `POST /search` accepts `{"vector":[...],"k":10,"ef_search":64}`, and `GET /vectors/{item_id}` returns vector plus metadata. Default dimension is 128. Existing data is loaded from `data/index.json`; this is a new v2 storage file, so back up any previous project data before migrating. The v2 index persists vectors, metadata and graph topology. It does not automatically import an old NPZ or differently formatted index file.

The graph implementation is educational and intended for local experimentation. Benchmark results depend on your hardware and dataset; don't treat demo metrics as production guarantees.
