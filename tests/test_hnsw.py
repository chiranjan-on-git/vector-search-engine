import numpy as np
import pytest
from vector_search.hnsw import HNSWIndex
from vector_search.store import VectorStore

def test_basic_search_and_metadata():
    idx=HNSWIndex(3,seed=1); assert idx.search([0,0,0])==[]
    idx.add([0,0,0],"zero",{"tag":"origin"}); idx.add([1,0,0],"one"); idx.add([5,0,0],"five")
    result=idx.search([0.1,0,0],2,10); assert [x["id"] for x in result]==["zero","one"]
    assert result[0]["metadata"]=={"tag":"origin"}

def test_validation_and_batch_atomicity():
    idx=HNSWIndex(2)
    with pytest.raises(ValueError): idx.add([1,2,3],"bad")
    idx.add([1,2],"ok")
    with pytest.raises(ValueError,match="duplicate"): idx.add([2,3],"ok")
    with pytest.raises(ValueError): idx.search([float("nan"),0])
    with pytest.raises(ValueError): idx.add_many([[2,3],[3,4]],["new","ok"])
    assert len(idx)==1

def test_persistence_round_trip(tmp_path):
    rng=np.random.default_rng(9); vectors=rng.normal(size=(100,8)).astype(np.float32)
    store=VectorStore(8,seed=9); store.add_many(vectors,[f"v{i}" for i in range(100)],[{"i":i} for i in range(100)])
    loaded=VectorStore.load(store.save(tmp_path/"index.npz")); assert len(loaded)==100
    assert loaded.get("v4")["metadata"]=={"i":4}
    assert [x["id"] for x in loaded.search(vectors[0],5,30)]==[x["id"] for x in store.search(vectors[0],5,30)]

def test_small_dataset_recall():
    rng=np.random.default_rng(3); vectors=rng.normal(size=(300,12)).astype(np.float32)
    idx=HNSWIndex(12,m=8,ef_construction=100,seed=3); idx.add_many(vectors,[str(i) for i in range(300)])
    recalls=[]
    for q in vectors[:20]:
        exact={x["id"] for x in idx.exact_search(q,5)}; approx={x["id"] for x in idx.search(q,5,50)}
        recalls.append(len(exact&approx)/5)
    assert np.mean(recalls)>=0.8

def test_rest_api_and_shutdown_persistence(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from vector_search import api

    monkeypatch.setattr(api, "DATA_PATH", tmp_path / "api-index.npz")
    monkeypatch.setattr(api, "VECTOR_DIM", 3)
    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"status": "ok", "count": 0, "dimension": 3}
        response = client.post("/vectors", json={"items": [
            {"id": "a", "vector": [0, 0, 0], "metadata": {"label": "origin"}},
            {"id": "b", "vector": [1, 0, 0]},
        ]})
        assert response.status_code == 201
        result = client.post("/search", json={"vector": [0.1, 0, 0], "k": 1}).json()
        assert result["results"][0]["id"] == "a"
        assert client.get("/vectors/a").json()["metadata"] == {"label": "origin"}
    assert (tmp_path / "api-index.npz").exists()
