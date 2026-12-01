
# Vector Search Engine 2.0

### A High-Performance Approximate Nearest Neighbor Search Engine Built from Scratch

An HNSW-based vector search engine featuring custom graph indexing, persistent vector storage, REST API integration, interactive visualization, and empirical performance benchmarking against exact nearest-neighbor search.

Built with Python, NumPy, FastAPI, FAISS (for benchmarking), and React.

---

## Overview

Vector Search Engine 2.0 is a locally deployable approximate nearest-neighbor (ANN) retrieval system designed to efficiently search high-dimensional vector spaces.

The project implements a hierarchical navigable small-world (HNSW) graph for approximate nearest-neighbor retrieval, combining graph-based indexing and search with persistent storage and an interactive web dashboard.

The system focuses on exploring the trade-off between retrieval accuracy, query latency, index construction time, and graph configuration.

## Key Features

- **Custom HNSW Implementation:** Hierarchical graph-based approximate nearest-neighbor indexing with greedy traversal, beam search, and neighbor-selection heuristics.
- **Vector Storage:** Persistent storage of vectors, unique identifiers, and associated metadata.
- **REST API:** FastAPI-powered endpoints for vector insertion, retrieval, health monitoring, and nearest-neighbor queries.
- **Interactive Dashboard:** React-based dark-mode interface for monitoring the index, inserting vectors, running queries, inspecting graph structures, and exploring benchmark results.
- **Performance Benchmarking:** Comparison against exact NumPy brute-force squared-L2 search.
- **Configurable Search:** Experimentation with graph connectivity (M), construction effort (ef_construction), and search effort (ef_search).
- **Local-First Architecture:** Runs locally on macOS without requiring an external vector database.

---

## Technology Stack

| Component | Technology |
|---|---|
| Core engine | Python |
| Numerical computation | NumPy |
| Approximate search | Custom HNSW |
| API framework | FastAPI |
| API server | Uvicorn |
| Benchmark baseline | NumPy exact search |
| ANN comparison | FAISS |
| Frontend | React |
| Frontend tooling | Vite |
| Language | JavaScript / Python |

---

## Architecture

The system follows a modular architecture:

```text
                  USER
                   |
                   v
          REACT DASHBOARD
                   |
                   v
             FASTAPI REST
                   |
          +--------+--------+
          |                 |
          v                 v
    VECTOR STORAGE      SEARCH ENGINE
          |                 |
          |                 v
          |             HNSW INDEX
          |                 |
          |          +------+------+
          |          |             |
          |          v             v
          |      GRAPH LAYERS   NEIGHBOR
          |                     SELECTION
          |          |
          |          v
          |      BEAM SEARCH
          |          |
          +----------+
                |
                v
          SEARCH RESULTS
                |
                v
          REACT DASHBOARD
```

### Search Pipeline

1. Receive a query vector through the REST API.
2. Enter the HNSW graph through its upper hierarchical layers.
3. Perform greedy traversal to identify promising entry points.
4. Descend through graph layers.
5. Perform candidate exploration using beam search.
6. Return the top-k approximate nearest neighbors with distance scores and metadata.

---

## Performance Benchmarks

Benchmarks were conducted locally using:

- Dataset size: 10,000 vectors
- Vector dimensions: 128
- Number of queries: 200
- Requested neighbors: k = 10
- Ground-truth baseline: Exact NumPy squared-L2 top-k search

### Benchmark Results

The following results were obtained from actual local benchmark runs.

| M | ef_construction | ef_search | Recall@10 | Avg latency |
|---:|---:|---:|---:|---:|
| 16 | 200 | 128 | 83.35% | 2.080 ms |
| 16 | 200 | 256 | 89.00% | 3.077 ms |
| 16 | 200 | 384 | 91.30% | 4.143 ms |
| 24 | 200 | 128 | **90.30%** | **2.489 ms** |
| 24 | 200 | 256 | **94.00%** | 4.142 ms |

### Best Observed Accuracy

**94.00% Recall@10**

Configuration:
- M: 24
- ef_construction: 200
- ef_search: 256

Performance:
- Average latency: 4.1423 ms
- Median latency (p50): 4.0775 ms
- p95 latency: 4.7745 ms
- p99 latency: 5.0107 ms
- Throughput: 241.41 queries/second
- Index construction time: 66.89 seconds

### Lower-Latency Configuration

**90.30% Recall@10**

Configuration:
- M: 24
- ef_construction: 200
- ef_search: 128

Performance:
- Average latency: 2.4894 ms
- Median latency (p50): 2.4902 ms
- p95 latency: 2.5903 ms
- p99 latency: 2.6267 ms
- Throughput: 401.71 queries/second
- Index construction time: 63.03 seconds

These experiments demonstrate the impact of graph connectivity and search breadth on retrieval accuracy and query performance.

### Recall@k

Recall@k measures the proportion of true nearest neighbors recovered by approximate search.

It is calculated as:

```text
Recall@k =
    Number of true nearest neighbors retrieved
    ------------------------------------------
             Total number of neighbors (k)
```

The reported Recall@10 is averaged across the benchmark query set.

---

## Project Structure

```text
vector-search-engine-2/
│
├── vector_search/
│   ├── __init__.py
│   ├── api.py
│   └── ...
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── ...
│
├── scripts/
│   └── benchmark.py
│
├── tests/
│
├── data/
│
├── seed_demo.py
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation and Setup

### Requirements

- macOS
- Python 3.11+
- Node.js and npm
- Visual Studio Code

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd vector-search-engine-2
```

### 2. Set up Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Start the backend

```bash
uvicorn vector_search.api:app --reload
```

Backend:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

### 4. Start the frontend

Open another VS Code terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend:

http://localhost:5173

### 5. Load demonstration vectors

With the backend running, open another terminal at the project root:

```bash
source .venv/bin/activate
python seed_demo.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Engine information |
| GET | `/health` | Health status |
| POST | `/vectors` | Insert vectors |
| POST | `/search` | Search nearest neighbors |
| GET | `/vectors/{item_id}` | Retrieve a stored vector |

### Example Search Request

```json
{
  "vector": [1.0, 0.0, 0.0],
  "k": 3,
  "ef_search": 64
}
```

The example illustrates the request structure. Use a vector matching the configured index dimension.

---

## Running Benchmarks

The benchmark script compares approximate HNSW retrieval with exact NumPy brute-force search.

Example:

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

Change `ef_search` to compare different accuracy and latency trade-offs:

```bash
--ef-search 256
```

```bash
--ef-search 384
```

---

## Engineering Highlights

- Implemented graph-based approximate nearest-neighbor retrieval.
- Explored hierarchical indexing and graph connectivity.
- Integrated persistent vector storage and metadata management.
- Developed REST interfaces for vector operations.
- Built an interactive dashboard for search and index inspection.
- Designed reproducible experiments against an exact-search baseline.
- Evaluated recall, average latency, p50, p95, p99, throughput, and construction time.
- Investigated the relationship between HNSW parameters and retrieval performance.

---

## Author

**Chiranjan**

Vector Search Engine 2.0

An independent engineering project exploring approximate nearest-neighbor algorithms, vector retrieval systems, search optimization, and interactive system observability.
