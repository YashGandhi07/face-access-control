"""Embedder interface. Takes an already-detected face (image + landmarks)
and returns a normalized embedding vector -- detection is a separate
concern (app/detection), this module only turns a face crop into a vector.
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Embedder(Protocol):
    dim: int

    def embed(
        self, image_bgr: NDArray[np.uint8], landmarks: NDArray[np.float32]
    ) -> NDArray[np.float32]: ...
