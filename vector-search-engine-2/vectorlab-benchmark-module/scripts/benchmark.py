#!/usr/bin/env python3
"""Build a deterministic synthetic HNSW dataset and report measured retrieval quality."""
import argparse, json, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from vector_search.engine import VectorIndex
from vector_search.benchmarking import benchmark_index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=1000, help='number of synthetic vectors (default: 1000)')
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--queries', type=int, default=100)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--m', type=int, default=16)
    p.add_argument('--ef-construction', type=int, default=200)
    p.add_argument('--ef-search', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--faiss', action='store_true', help='also run FAISS exact/flat comparison if faiss-cpu is installed')
    args = p.parse_args()
    if args.n < 2 or args.dim < 1:
        p.error('--n must be >= 2 and --dim must be >= 1')
    if args.k < 1 or args.k > args.n:
        p.error('--k must be between 1 and --n')

    rng = np.random.default_rng(args.seed)
    data = rng.normal(size=(args.n, args.dim)).astype(np.float32)
    idx = VectorIndex(dim=args.dim, m=args.m, ef_construction=args.ef_construction,
                      seed=args.seed, storage_path='data/benchmark-temporary.json')
    start = time.perf_counter()
    for i, vector in enumerate(data):
        idx.add(f'bench-{i}', vector, {'synthetic': True})
    build_ms = (time.perf_counter() - start) * 1000
    # Use a bounded query count and avoid the API's fixed 128-D assumptions.
    q_count = min(args.queries, args.n)
    selected = rng.choice(args.n, size=q_count, replace=False)
    queries = data[selected] + rng.normal(0, 0.01, size=(q_count, args.dim)).astype(np.float32)
    latencies, recalls = [], []
    for q in queries:
        d = np.sum((data - q) ** 2, axis=1)
        exact_ix = np.argpartition(d, args.k-1)[:args.k]
        exact = {f'bench-{i}' for i in exact_ix[np.argsort(d[exact_ix])]}
        t = time.perf_counter(); got = idx.search(q, args.k, args.ef_search)
        latencies.append((time.perf_counter()-t)*1000)
        recalls.append(len(exact & {x['id'] for x in got}) / args.k)
    lat=np.asarray(latencies)
    report={
      'dataset': {'vectors':args.n,'dimension':args.dim},
      'configuration': {'m':args.m,'ef_construction':args.ef_construction,'ef_search':args.ef_search,'k':args.k,'queries':q_count},
      'build_time_ms':round(build_ms,3),
      'metrics': {'recall_at_k':round(float(np.mean(recalls)),6),'latency_avg_ms':round(float(np.mean(lat)),4),'latency_p50_ms':round(float(np.percentile(lat,50)),4),'latency_p95_ms':round(float(np.percentile(lat,95)),4),'latency_p99_ms':round(float(np.percentile(lat,99)),4),'throughput_qps':round(q_count/(float(np.sum(lat))/1000),2)},
      'baseline':'Exact NumPy squared-L2 top-k'
    }
    if args.faiss:
      try:
        import faiss
        faiss_index=faiss.IndexHNSWFlat(args.dim,args.m,faiss.METRIC_L2)
        faiss_index.hnsw.efConstruction=args.ef_construction
        t=time.perf_counter(); faiss_index.add(data)
        report['faiss_hnsw_build_time_ms']=round((time.perf_counter()-t)*1000,3)
        faiss_index.hnsw.efSearch=args.ef_search
        faiss_lat=[]; faiss_rec=[]
        for q in queries:
          d=np.sum((data-q)**2,axis=1); ix=np.argpartition(d,args.k-1)[:args.k]
          exact={int(i) for i in ix[np.argsort(d[ix])]}
          t=time.perf_counter(); _, found=faiss_index.search(np.ascontiguousarray(q.reshape(1,-1)),args.k)
          faiss_lat.append((time.perf_counter()-t)*1000)
          faiss_rec.append(len(exact & set(map(int,found[0])))/args.k)
        report['faiss_hnsw_metrics']={'recall_at_k':round(float(np.mean(faiss_rec)),6),'latency_avg_ms':round(float(np.mean(faiss_lat)),4),'latency_p50_ms':round(float(np.percentile(faiss_lat,50)),4),'latency_p95_ms':round(float(np.percentile(faiss_lat,95)),4)}
      except ImportError:
        report['faiss_note']='FAISS is not installed. Install with: pip install -e ".[faiss]"'
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
