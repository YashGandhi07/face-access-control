"""Mask detector interface. Takes a face crop (bbox in the original image,
not yet aligned) and returns a mask/no-mask verdict + confidence -- same
shape as app/liveness/base.py's LivenessDetector.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MaskResult:
    has_mask: bool
    score: float  # confidence in [0, 1] for the winning class


class MaskDetector(Protocol):
    def check(
        self, image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> MaskResult: ...
