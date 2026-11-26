import argparse, json
import numpy as np
from .store import VectorStore

def main():
    parser = argparse.ArgumentParser(description="Vector Search Engine")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="build, persist, reload and query a sample index")
    demo.add_argument("--count", type=int, default=1000); demo.add_argument("--dim", type=int, default=128)
    demo.add_argument("--path", default="data/demo.npz")
    args = parser.parse_args()
    if args.command == "demo":
        rng = np.random.default_rng(7); vectors = rng.normal(size=(args.count, args.dim)).astype(np.float32)
        store = VectorStore(args.dim); store.add_many(vectors, [f"item-{i}" for i in range(args.count)], [{"source":"demo", "row":i} for i in range(args.count)])
        path = store.save(args.path); restored = VectorStore.load(path)
        print(json.dumps({"saved_to":str(path), "count":len(restored), "query_results":restored.search(vectors[0], 5)}, indent=2))
if __name__ == "__main__": main()
