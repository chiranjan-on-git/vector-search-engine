import argparse, json, urllib.request
def main():
    p=argparse.ArgumentParser(); p.add_argument("command",choices=["demo"]); args=p.parse_args()
    from .engine import VectorIndex
    idx=VectorIndex()
    for i in range(1000):
        import numpy as np
        idx.add(f"demo-{i}",np.random.default_rng(i).normal(size=128).tolist(),{"source":"demo"})
    q=idx.vectors["demo-0"]
    print(json.dumps(idx.search(q,5,64),indent=2))
