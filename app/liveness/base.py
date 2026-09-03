"""Liveness detector interface. Takes a face crop (bbox in the original
image, not yet aligned/cropped -- the model handles its own crop) and
returns a live/spoof verdict + confidence.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class LivenessResult:
    is_live: bool
    score: float  # confidence in [0, 1] for the winning class


class LivenessDetector(Protocol):
    def check(
        self, image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> LivenessResult: ...
