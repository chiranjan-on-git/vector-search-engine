"""Benchmark recall@k and latency against exact NumPy; optionally compare FAISS."""
import argparse, statistics, time
import numpy as np
from vector_search.hnsw import HNSWIndex

def main():
    p = argparse.ArgumentParser(); p.add_argument("--count",type=int,default=10000); p.add_argument("--dim",type=int,default=128)
    p.add_argument("--queries",type=int,default=100); p.add_argument("--k",type=int,default=10); p.add_argument("--m",type=int,default=16)
    p.add_argument("--ef-construction",type=int,default=200); p.add_argument("--ef-search",type=int,default=100)
    p.add_argument("--seed",type=int,default=123); p.add_argument("--faiss",action="store_true"); a=p.parse_args()
    rng=np.random.default_rng(a.seed); vectors=rng.normal(size=(a.count,a.dim)).astype(np.float32)
    queries=rng.normal(size=(a.queries,a.dim)).astype(np.float32); index=HNSWIndex(a.dim,a.m,a.ef_construction,a.seed)
    t=time.perf_counter(); index.add_many(vectors,[str(i) for i in range(a.count)]); build=time.perf_counter()-t
    t=time.perf_counter(); truth=[{r["id"] for r in index.exact_search(q,a.k)} for q in queries]; exact=time.perf_counter()-t
    latencies=[]; recall=0.0
    for q, expected in zip(queries,truth):
        t=time.perf_counter(); found=index.search(q,a.k,a.ef_search); latencies.append((time.perf_counter()-t)*1000)
        recall += len({r["id"] for r in found}&expected)/a.k
    print(f"Vectors={a.count:,} dimensions={a.dim} queries={a.queries}")
    print(f"HNSW build={build:.3f}s recall@{a.k}={recall/a.queries:.2%}")
    print(f"HNSW latency median={statistics.median(latencies):.3f}ms p95={np.percentile(latencies,95):.3f}ms")
    print(f"Exact NumPy baseline={exact:.3f}s total ({exact/a.queries*1000:.3f}ms/query)")
    if a.faiss:
        try: import faiss
        except ImportError as exc: raise SystemExit("Install optional FAISS with: pip install -e '.[faiss]'") from exc
        faiss_index=faiss.IndexHNSWFlat(a.dim,a.m)
        faiss_index.hnsw.efConstruction=a.ef_construction
        faiss_index.hnsw.efSearch=a.ef_search
        t=time.perf_counter(); faiss_index.add(vectors); faiss_build=time.perf_counter()-t
        faiss_latencies=[]; faiss_recall=0.0
        for query, expected in zip(queries,truth):
            t=time.perf_counter(); _, row=faiss_index.search(query.reshape(1,-1),a.k)
            faiss_latencies.append((time.perf_counter()-t)*1000)
            faiss_recall += len(set(map(str,row[0]))&expected)/a.k
        print(f"FAISS HNSW build={faiss_build:.3f}s recall@{a.k}={faiss_recall/a.queries:.2%}")
        print(f"FAISS HNSW latency median={statistics.median(faiss_latencies):.3f}ms p95={np.percentile(faiss_latencies,95):.3f}ms")
if __name__ == "__main__": main()
