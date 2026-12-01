from pathlib import Path
from typing import Any
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from .engine import VectorIndex
from .benchmarking import benchmark_index

DATA = Path("data/index.json")
index = VectorIndex(dim=128, storage_path=DATA)
index.load()
app = FastAPI(title="Vector Search Engine", version="2.0.0",
              description="Local HNSW vector search and analytics API")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class VectorInput(BaseModel):
    id: str
    vector: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)
class AddVectorsRequest(BaseModel):
    items: list[VectorInput]
class SearchRequest(BaseModel):
    vector: list[float]
    k: int = Field(default=10, ge=1, le=1000)
    ef_search: int = Field(default=64, ge=1, le=10000)

class BenchmarkRequest(BaseModel):
    queries: int = Field(default=50, ge=1, le=500)
    k: int = Field(default=10, ge=1, le=1000)
    ef_search: int = Field(default=64, ge=1, le=10000)
    seed: int = Field(default=7, ge=0, le=2**32-1)

@app.get("/")
def root():
    return {"name":"Vector Search Engine","version":"2.0.0","status":"running","docs":"/docs","health":"/health"}
@app.get("/health")
def health():
    return {"status":"ok","count":len(index.vectors),"dimension":index.dim}
@app.get("/stats")
def stats():
    return index.stats()
@app.post("/vectors", status_code=201)
def add_vectors(req: AddVectorsRequest):
    try:
        index.add_many([x.model_dump() for x in req.items])
        index.save()
        return {"inserted":len(req.items),"count":len(index.vectors)}
    except ValueError as e: raise HTTPException(status_code=400, detail=str(e))
@app.post("/search")
def search(req: SearchRequest):
    try:
        started=time.perf_counter()
        results=index.search(req.vector, req.k, req.ef_search)
        elapsed=(time.perf_counter()-started)*1000
        return {"results":results,"count":len(results),"latency_ms":round(elapsed,3)}
    except ValueError as e: raise HTTPException(status_code=400, detail=str(e))
@app.get("/vectors/{item_id}")
def get_vector(item_id: str):
    result=index.get(item_id)
    if result is None: raise HTTPException(status_code=404, detail="vector not found")
    return result
@app.delete("/vectors/{item_id}")
def delete_vector(item_id: str):
    # Rebuild graph from remaining vectors to keep graph consistent.
    if item_id not in index.vectors: raise HTTPException(status_code=404, detail="vector not found")
    old=[{"id":k,"vector":v.tolist(),"metadata":index.metadata[k]} for k,v in index.vectors.items() if k!=item_id]
    index.vectors.clear(); index.metadata.clear(); index.levels.clear(); index.graph.clear()
    index.entrypoint=None; index.max_level=-1
    for item in old: index.add(item["id"],item["vector"],item["metadata"])
    index.save()
    return {"deleted":item_id,"count":len(index.vectors)}

@app.post("/benchmarks/run")
def run_benchmark(req: BenchmarkRequest):
    try:
        return benchmark_index(index, queries=req.queries, k=req.k,
                               ef_search=req.ef_search, seed=req.seed)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
