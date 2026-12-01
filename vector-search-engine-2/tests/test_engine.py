import numpy as np
from vector_search.engine import VectorIndex

def test_insert_search_and_duplicate(tmp_path):
    idx=VectorIndex(storage_path=tmp_path/"index.json")
    idx.add_many([
        {"id":"a","vector":[1.0]+[0.0]*127,"metadata":{"label":"Apple"}},
        {"id":"b","vector":[0.0,1.0]+[0.0]*126,"metadata":{"label":"Banana"}},
        {"id":"c","vector":[0.9,0.1]+[0.0]*126,"metadata":{"label":"Near Apple"}},
    ])
    assert [x["id"] for x in idx.search([1.0]+[0.0]*127,3)] == ["a","c","b"]
    try: idx.add("a",[0.0]*128)
    except ValueError: pass
    else: assert False

def test_persistence(tmp_path):
    path=tmp_path/"index.json"
    idx=VectorIndex(storage_path=path)
    idx.add("a",[1.0]+[0.0]*127,{"label":"Apple"})
    idx.save()
    restored=VectorIndex(storage_path=path)
    assert restored.load()
    assert restored.get("a")["metadata"]["label"] == "Apple"
