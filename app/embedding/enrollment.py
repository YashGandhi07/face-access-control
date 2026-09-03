"""Multi-shot enrollment: average embeddings from multiple images of the
same person into one representative vector.

Per FACE_DETECTION.md section 3c: with no fine-tuning (see
arcface_embedder.py's rationale), multi-shot enrollment is how this system
compensates for pretrained-embedding noise on any single photo (lighting,
angle, expression) -- not a fallback, the intended path for this population size.
"""

import numpy as np
from numpy.typing import NDArray


def enroll_multi_shot(embeddings: list[NDArray[np.float32]]) -> NDArray[np.float32]:
    """Averages >=1 normalized embeddings and re-normalizes the result."""
    if not embeddings:
        raise ValueError("need at least one embedding to enroll")

    stacked = np.stack(embeddings, axis=0)
    mean = stacked.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm == 0.0:
        raise ValueError("mean embedding norm is zero -- degenerate input")
    return (mean / norm).astype(np.float32)
