import numpy as np


def nearest_similarity(queries: np.ndarray, references: np.ndarray) -> np.ndarray:
    counts = np.bitwise_count(references).sum(axis=1)
    nearest = np.zeros(len(queries), dtype=np.float32)
    for index, query in enumerate(queries):
        shared = np.bitwise_count(references & query).sum(axis=1)
        union = counts + np.bitwise_count(query).sum() - shared
        nearest[index] = (shared / np.maximum(union, 1)).max()
    return nearest
