"""REST API: uvicorn vector_search.api:app --reload"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .store import VectorStore
DATA_PATH = Path(os.getenv("VECTOR_STORE_PATH", "data/vectors.npz"))
VECTOR_DIM = int(os.getenv("VECTOR_DIM", "128"))
class VectorInput(BaseModel):
    id: str = Field(min_length=1)
    vector: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)
class AddVectorsRequest(BaseModel): items: list[VectorInput] = Field(min_length=1)
class SearchRequest(BaseModel):
    vector: list[float]
    k: int = Field(default=10, ge=1, le=1000)
    ef_search: int = Field(default=64, ge=1, le=10000)
@asynccontextmanager
async def lifespan(app):
    app.state.store = VectorStore.load(DATA_PATH) if DATA_PATH.exists() else VectorStore(VECTOR_DIM)
    yield
    app.state.store.save(DATA_PATH)
app = FastAPI(title="Vector Search Engine", version="1.0.0", lifespan=lifespan)

@app.get("/")
def root():
    return {
        "name": "Vector Search Engine",
        "status": "running",
        "version": "1.0.0",
        "description": "HNSW-based approximate nearest-neighbor search engine",
        "documentation": "/docs",
        "health": "/health",
        "endpoints": {
            "insert_vectors": "POST /vectors",
            "search": "POST /search",
            "get_vector": "GET /vectors/{item_id}"
        }
    }

def get_store():
    store = getattr(app.state, "store", None)
    if store is None:
        store = VectorStore(VECTOR_DIM); app.state.store = store
    return store
@app.get("/health")
def health():
    store = get_store(); return {"status": "ok", "count": len(store), "dimension": store.dim}
@app.post("/vectors", status_code=201)
def add_vectors(request: AddVectorsRequest):
    try:
        get_store().add_many([x.vector for x in request.items], [x.id for x in request.items], [x.metadata for x in request.items])
    except (ValueError, TypeError) as exc: raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"inserted": len(request.items), "count": len(get_store())}
@app.post("/search")
def search(request: SearchRequest):
    try: results = get_store().search(request.vector, request.k, request.ef_search)
    except (ValueError, TypeError) as exc: raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"results": results, "count": len(get_store())}
@app.get("/vectors/{item_id}")
def get_vector(item_id: str):
    item = get_store().get(item_id)
    if item is None: raise HTTPException(status_code=404, detail="vector not found")
    return item
