"""FAISS index over enrolled-identity embeddings, using inner product on
pre-normalized vectors -- equivalent to cosine similarity, and faster than
computing cosine distances by hand.

FAISS itself only stores vectors against integer ids; this wraps that with
an identity-name lookup, since the rest of the system deals in names.
"""

import faiss
import numpy as np
from numpy.typing import NDArray


class FaceIndex:
    def __init__(self, dim: int) -> None:
        self._dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._names: list[str] = []

    def add(self, identity_name: str, embedding: NDArray[np.float32]) -> None:
        if embedding.shape != (self._dim,):
            raise ValueError(f"expected embedding shape ({self._dim},), got {embedding.shape}")
        self._index.add(embedding.reshape(1, -1))
        self._names.append(identity_name)

    def search(self, embedding: NDArray[np.float32], k: int = 1) -> list[tuple[str, float]]:
        if self._index.ntotal == 0:
            return []
        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(embedding.reshape(1, -1), k)
        return [(self._names[i], float(s)) for s, i in zip(scores[0], indices[0], strict=True) if i != -1]

    def clear(self) -> None:
        """Drops every vector, resetting the index to empty. Callers that
        rebuild the index from the DB (the source of truth) on a recurring
        basis -- e.g. app.pipeline.index_loader.load_index_and_profiles,
        called on every macOS wake event by wake_watcher.py -- must call
        this first, or repeated rebuilds silently accumulate duplicate
        vectors for the same identity forever.
        """
        self._index.reset()
        self._names.clear()

    def __len__(self) -> int:
        return self._index.ntotal
