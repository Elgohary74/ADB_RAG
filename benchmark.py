import time
import numpy as np

from search import exact_search, SimpleHNSW


def recall_at_k(reference: list[str], approximate: list[str]) -> float:
    return len(set(reference).intersection(approximate)) / len(reference)


def main() -> None:
    rng = np.random.default_rng(202300526)
    vectors = rng.normal(size=(1000, 32))
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True),
                          np.finfo(float).eps)
    queries = rng.normal(size=(10, 32))
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True),
                          np.finfo(float).eps)
    ids = [f"v{i:04d}" for i in range(len(vectors))]

    hnsw = SimpleHNSW(vectors, ids, M=16, seed=202300526)
    print("| setting | mean recall@10 | mean query time (ms) |")
    print("|---|---:|---:|")
    for ef in (10, 50):
        recalls = []
        timings = []
        trace = None
        for i, query in enumerate(queries):
            reference = [r.identifier for r in exact_search(query, vectors, ids, 10)]
            start = time.perf_counter()
            approximate = [r.identifier for r in hnsw.search(query, k=10, ef=ef)]
            timings.append((time.perf_counter() - start) * 1000)
            recalls.append(recall_at_k(reference, approximate))
            if i == 0:
                trace = dict(hnsw.trace)
        print(f"| ef={ef}, k=10, M=16 | {np.mean(recalls):.4f} "
              f"| {np.mean(timings):.4f} |")

    print("\nHNSW trace for first ef=50 query:")
    hnsw.search(queries[0], k=10, ef=50)
    print(hnsw.trace)


if __name__ == "__main__":
    main()
