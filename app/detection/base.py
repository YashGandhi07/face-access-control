"""Detector interface. Every detector implementation returns the same shape
so the rest of the pipeline (and tests, via mocking) doesn't care which
detector backend is in use.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FaceDetection:
    # (x1, y1, x2, y2) in pixel coords
    bbox: tuple[float, float, float, float]
    confidence: float
    # 5-point landmarks in pixel coords, order: left_eye, right_eye, nose,
    # left_mouth, right_mouth (InsightFace / ArcFace convention)
    landmarks: NDArray[np.float32]  # shape (5, 2)


class Detector(Protocol):
    def detect(self, image_bgr: NDArray[np.uint8]) -> list[FaceDetection]: ...
