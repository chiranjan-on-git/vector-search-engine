"""NumPy-backed HNSW approximate nearest-neighbor index using squared L2 distance."""
from __future__ import annotations
import heapq, math
from typing import Iterable
import numpy as np

class HNSWIndex:
    def __init__(self, dim: int, m: int = 16, ef_construction: int = 200, seed: int = 42):
        if dim < 1: raise ValueError("dim must be positive")
        if m < 2: raise ValueError("m must be at least 2")
        if ef_construction < m: raise ValueError("ef_construction must be >= m")
        self.dim, self.m, self.m0 = int(dim), int(m), 2 * int(m)
        self.ef_construction = int(ef_construction)
        self._rng = np.random.default_rng(seed)
        self.vectors: list[np.ndarray] = []; self.ids: list[str] = []; self.metadata: list[dict] = []
        self.levels: list[int] = []; self.neighbors: list[list[list[int]]] = []
        self.entry_point: int | None = None; self.max_level = -1; self._id_to_pos: dict[str, int] = {}

    def __len__(self): return len(self.vectors)
    @staticmethod
    def _distance(a, b):
        delta = a - b
        return float(np.dot(delta, delta))
    def _random_level(self):
        u = max(float(self._rng.random()), np.finfo(float).tiny)
        return int(-math.log(u) / math.log(self.m))
    def _greedy_search(self, query, entry, level):
        current = entry; current_dist = self._distance(query, self.vectors[current])
        changed = True
        while changed:
            changed = False
            for neighbor in self.neighbors[current][level]:
                d = self._distance(query, self.vectors[neighbor])
                if d < current_dist: current, current_dist, changed = neighbor, d, True
        return current
    def _search_layer(self, query, entries: Iterable[int], ef: int, level: int):
        visited = set(); candidates = []; best = []
        for entry in entries:
            if entry in visited: continue
            visited.add(entry); d = self._distance(query, self.vectors[entry])
            heapq.heappush(candidates, (d, entry)); heapq.heappush(best, (-d, entry))
        while candidates:
            d, current = heapq.heappop(candidates)
            if len(best) >= ef and d > -best[0][0]: break
            for neighbor in self.neighbors[current][level]:
                if neighbor in visited: continue
                visited.add(neighbor); nd = self._distance(query, self.vectors[neighbor])
                if len(best) < ef or nd < -best[0][0]:
                    heapq.heappush(candidates, (nd, neighbor)); heapq.heappush(best, (-nd, neighbor))
                    if len(best) > ef: heapq.heappop(best)
        return sorted([(-d, p) for d, p in best], key=lambda x: x[0])
    def _select_neighbors(self, query, candidates, limit):
        selected, rejected = [], []
        for _, candidate in candidates:
            if all(self._distance(self.vectors[candidate], self.vectors[chosen]) >= self._distance(self.vectors[candidate], query) for chosen in selected):
                selected.append(candidate)
                if len(selected) == limit: return selected
            else: rejected.append(candidate)
        selected.extend(rejected[:max(0, limit-len(selected))])
        return selected
    def _prune(self, node, level, limit):
        links = self.neighbors[node][level]
        if len(links) > limit:
            ranked = sorted((self._distance(self.vectors[node], self.vectors[n]), n) for n in links)
            self.neighbors[node][level] = self._select_neighbors(self.vectors[node], ranked, limit)
    def add(self, vector, item_id: str, metadata: dict | None = None):
        if not isinstance(item_id, str) or not item_id: raise ValueError("item_id must be a non-empty string")
        if item_id in self._id_to_pos: raise ValueError(f"duplicate id: {item_id}")
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape != (self.dim,): raise ValueError(f"expected vector shape ({self.dim},), got {vec.shape}")
        if not np.isfinite(vec).all(): raise ValueError("vector values must all be finite")
        vec = vec.copy(); pos = len(self.vectors); level = self._random_level()
        self.vectors.append(vec); self.ids.append(item_id); self.metadata.append(dict(metadata or {}))
        self.levels.append(level); self.neighbors.append([[] for _ in range(level+1)]); self._id_to_pos[item_id] = pos
        if self.entry_point is None: self.entry_point, self.max_level = pos, level; return
        entry = self.entry_point
        for layer in range(self.max_level, level, -1): entry = self._greedy_search(vec, entry, layer)
        for layer in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(vec, [entry], self.ef_construction, layer)
            limit = self.m0 if layer == 0 else self.m
            selected = self._select_neighbors(vec, candidates, limit); self.neighbors[pos][layer] = selected
            for neighbor in selected:
                self.neighbors[neighbor][layer].append(pos); self._prune(neighbor, layer, limit)
            if candidates: entry = candidates[0][1]
        if level > self.max_level: self.entry_point, self.max_level = pos, level
    def add_many(self, vectors, ids: list[str], metadata: list[dict] | None = None):
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim: raise ValueError(f"expected a 2D array with shape (n, {self.dim})")
        if len(ids) != len(arr): raise ValueError("ids length must match vectors length")
        if metadata is not None and len(metadata) != len(arr): raise ValueError("metadata length must match vectors length")
        # Validate the complete batch before mutating the index.
        if len(set(ids)) != len(ids) or any(x in self._id_to_pos for x in ids): raise ValueError("duplicate id in batch or existing index")
        if not np.isfinite(arr).all(): raise ValueError("vector values must all be finite")
        for i, (vec, item_id) in enumerate(zip(arr, ids)): self.add(vec, item_id, None if metadata is None else metadata[i])
    def search(self, query, k: int = 10, ef_search: int = 64):
        if k < 1: raise ValueError("k must be positive")
        if ef_search < 1: raise ValueError("ef_search must be positive")
        if not self.vectors: return []
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.dim,): raise ValueError(f"expected query shape ({self.dim},), got {q.shape}")
        if not np.isfinite(q).all(): raise ValueError("query values must all be finite")
        entry = self.entry_point
        for layer in range(self.max_level, 0, -1): entry = self._greedy_search(q, entry, layer)
        found = self._search_layer(q, [entry], max(ef_search, k), 0)
        return [{"id": self.ids[p], "distance": float(d), "metadata": self.metadata[p]} for d, p in found[:k]]
    def exact_search(self, query, k: int = 10):
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.dim,): raise ValueError(f"expected query shape ({self.dim},), got {q.shape}")
        ranked = sorted((self._distance(q, v), i) for i, v in enumerate(self.vectors))[:k]
        return [{"id": self.ids[p], "distance": float(d), "metadata": self.metadata[p]} for d, p in ranked]
    def to_payload(self):
        return {"dim": self.dim, "m": self.m, "ef_construction": self.ef_construction, "ids": self.ids,
                "metadata": self.metadata, "levels": self.levels, "neighbors": self.neighbors,
                "entry_point": self.entry_point, "max_level": self.max_level, "rng_state": self._rng.bit_generator.state}
    @classmethod
    def from_payload(cls, payload, vectors):
        index = cls(int(payload["dim"]), int(payload["m"]), int(payload["ef_construction"]))
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape != (len(payload["ids"]), index.dim): raise ValueError("saved vectors do not match index metadata")
        index.vectors = [row.copy() for row in matrix]; index.ids = list(payload["ids"]); index.metadata = list(payload["metadata"])
        index.levels = [int(x) for x in payload["levels"]]; index.neighbors = payload["neighbors"]
        index.entry_point = payload["entry_point"]; index.max_level = int(payload["max_level"])
        index._id_to_pos = {item_id: i for i, item_id in enumerate(index.ids)}
        if len(index._id_to_pos) != len(index.ids) or not (len(index.metadata) == len(index.levels) == len(index.neighbors) == len(index.ids)):
            raise ValueError("inconsistent saved index metadata")
        index._rng.bit_generator.state = payload["rng_state"]
        return index
