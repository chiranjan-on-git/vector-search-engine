"""Thread-safe store with atomic compressed-NPZ persistence."""
import json, os, tempfile, threading
from pathlib import Path
import numpy as np
from .hnsw import HNSWIndex

class VectorStore:
    def __init__(self, dim, m=16, ef_construction=200, seed=42):
        self.index = HNSWIndex(dim, m, ef_construction, seed); self._lock = threading.RLock()
    @property
    def dim(self): return self.index.dim
    def __len__(self): return len(self.index)
    def add(self, vector, item_id, metadata=None):
        with self._lock: self.index.add(vector, item_id, metadata)
    def add_many(self, vectors, ids, metadata=None):
        with self._lock: self.index.add_many(vectors, ids, metadata)
    def search(self, query, k=10, ef_search=64):
        with self._lock: return self.index.search(query, k, ef_search)
    def get(self, item_id):
        with self._lock:
            pos = self.index._id_to_pos.get(item_id)
            if pos is None: return None
            return {"id": item_id, "vector": self.index.vectors[pos].tolist(), "metadata": self.index.metadata[pos]}
    def save(self, path):
        target = Path(path).expanduser().resolve(); target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            vectors = np.vstack(self.index.vectors).astype(np.float32) if len(self) else np.empty((0, self.dim), dtype=np.float32)
            payload = json.dumps(self.index.to_payload(), separators=(",", ":"))
            fd, temp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            try:
                with os.fdopen(fd, "wb") as handle:
                    np.savez_compressed(handle, vectors=vectors, payload=np.asarray(payload)); handle.flush(); os.fsync(handle.fileno())
                os.replace(temp, target)
            except Exception:
                try: os.unlink(temp)
                except FileNotFoundError: pass
                raise
        return target
    @classmethod
    def load(cls, path):
        with np.load(Path(path).expanduser().resolve(), allow_pickle=False) as data:
            vectors, payload = data["vectors"], json.loads(str(data["payload"].item()))
        obj = cls.__new__(cls); obj.index = HNSWIndex.from_payload(payload, vectors); obj._lock = threading.RLock(); return obj
