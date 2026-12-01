from __future__ import annotations
import json, math, random, threading, time
from pathlib import Path
from typing import Any
import numpy as np

class VectorIndex:
    """Small, dependency-light HNSW-style index with persistent vectors and graph.

    Implements hierarchical graph construction, greedy upper-layer descent and
    layer-0 best-first search. Distances are squared L2. Intended for learning
    and local experiments, not a drop-in production database.
    """
    def __init__(self, dim: int = 128, m: int = 16, ef_construction: int = 200,
                 seed: int = 42, storage_path: str | Path = "data/index"):
        self.dim, self.m, self.ef_construction = dim, m, ef_construction
        self.rng = random.Random(seed)
        self.vectors: dict[str, np.ndarray] = {}
        self.metadata: dict[str, dict[str, Any]] = {}
        self.levels: dict[str, int] = {}
        self.graph: dict[int, dict[str, set[str]]] = {}
        self.entrypoint: str | None = None
        self.max_level = -1
        self.lock = threading.RLock()
        self.storage_path = Path(storage_path)

    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a-b, a-b))

    def _greedy(self, q: np.ndarray, current: str, layer: int) -> str:
        changed = True
        while changed:
            changed = False
            best = self._dist(q, self.vectors[current])
            for nb in self.graph.get(layer, {}).get(current, ()):
                d = self._dist(q, self.vectors[nb])
                if d < best:
                    current, best, changed = nb, d, True
        return current

    def _search_layer(self, q: np.ndarray, entries: list[str], ef: int, layer: int) -> list[str]:
        import heapq
        visited = set(entries)
        candidates = [(self._dist(q, self.vectors[x]), x) for x in entries]
        heapq.heapify(candidates)
        best = sorted(candidates)[:ef]
        while candidates:
            d, cur = heapq.heappop(candidates)
            worst = best[-1][0] if len(best) >= ef else float("inf")
            if d > worst: break
            for nb in self.graph.get(layer, {}).get(cur, ()):
                if nb in visited: continue
                visited.add(nb)
                nd = self._dist(q, self.vectors[nb])
                if len(best) < ef or nd < best[-1][0]:
                    import bisect
                    bisect.insort(best, (nd, nb))
                    if len(best) > ef: best.pop()
                    heapq.heappush(candidates, (nd, nb))
        return [x for _, x in best]

    def _level(self) -> int:
        level, scale = 0, 1.0 / math.log(self.m)
        while self.rng.random() < math.exp(-level / scale) and level < 16:
            level += 1
        return level

    def add(self, item_id: str, vector: list[float] | np.ndarray, metadata: dict | None = None):
        with self.lock:
            if item_id in self.vectors: raise ValueError("duplicate id in batch or existing index")
            v = np.asarray(vector, dtype=np.float32)
            if v.shape != (self.dim,): raise ValueError(f"expected vector with {self.dim} dimensions")
            if not np.isfinite(v).all(): raise ValueError("vector contains non-finite values")
            level = self._level()
            self.vectors[item_id] = v
            self.metadata[item_id] = metadata or {}
            self.levels[item_id] = level
            for l in range(level + 1): self.graph.setdefault(l, {})[item_id] = set()
            if self.entrypoint is None:
                self.entrypoint, self.max_level = item_id, level
                return
            ep = self.entrypoint
            for l in range(self.max_level, level, -1):
                ep = self._greedy(v, ep, l)
            for l in range(min(level, self.max_level), -1, -1):
                candidates = self._search_layer(v, [ep], self.ef_construction, l)
                chosen = sorted(candidates, key=lambda x: self._dist(v, self.vectors[x]))[:self.m]
                for nb in chosen:
                    self.graph[l][item_id].add(nb)
                    self.graph[l][nb].add(item_id)
                    if len(self.graph[l][nb]) > self.m:
                        keep = sorted(self.graph[l][nb], key=lambda x: self._dist(self.vectors[nb], self.vectors[x]))[:self.m]
                        self.graph[l][nb] = set(keep)
                if candidates: ep = candidates[0]
            if level > self.max_level:
                self.entrypoint, self.max_level = item_id, level

    def add_many(self, items: list[dict]):
        ids = [x["id"] for x in items]
        if len(ids) != len(set(ids)) or any(x in self.vectors for x in ids):
            raise ValueError("duplicate id in batch or existing index")
        for item in items: self.add(item["id"], item["vector"], item.get("metadata", {}))

    def search(self, vector, k=10, ef_search=64):
        q = np.asarray(vector, dtype=np.float32)
        if q.shape != (self.dim,): raise ValueError(f"expected a 1D vector with {self.dim} dimensions")
        if not self.vectors: return []
        ep = self.entrypoint
        for l in range(self.max_level, 0, -1): ep = self._greedy(q, ep, l)
        ids = self._search_layer(q, [ep], max(k, ef_search), 0)
        return [{"id": x, "distance": self._dist(q, self.vectors[x]), "metadata": self.metadata.get(x, {})}
                for x in sorted(ids, key=lambda x: self._dist(q, self.vectors[x]))[:k]]

    def get(self, item_id):
        if item_id not in self.vectors: return None
        return {"id": item_id, "vector": self.vectors[item_id].tolist(), "metadata": self.metadata[item_id]}

    def stats(self):
        edges = sum(len(v) for layer in self.graph.values() for v in layer.values()) // 2
        return {"count": len(self.vectors), "dimension": self.dim, "m": self.m,
                "ef_construction": self.ef_construction, "max_level": self.max_level,
                "graph_layers": len(self.graph), "edges": edges,
                "storage_path": str(self.storage_path)}

    def save(self):
        with self.lock:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"dim": self.dim, "m": self.m, "ef_construction": self.ef_construction,
                       "vectors": {k:v.tolist() for k,v in self.vectors.items()},
                       "metadata": self.metadata, "levels": self.levels,
                       "graph": {str(l): {k: sorted(v) for k,v in layer.items()} for l,layer in self.graph.items()},
                       "entrypoint": self.entrypoint, "max_level": self.max_level}
            tmp = self.storage_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload))
            tmp.replace(self.storage_path)

    def load(self):
        if not self.storage_path.exists(): return False
        payload = json.loads(self.storage_path.read_text())
        self.dim, self.m, self.ef_construction = payload["dim"], payload["m"], payload["ef_construction"]
        self.vectors = {k:np.asarray(v,dtype=np.float32) for k,v in payload["vectors"].items()}
        self.metadata, self.levels = payload["metadata"], payload["levels"]
        self.graph = {int(l):{k:set(v) for k,v in layer.items()} for l,layer in payload["graph"].items()}
        self.entrypoint, self.max_level = payload["entrypoint"], payload["max_level"]
        return True
