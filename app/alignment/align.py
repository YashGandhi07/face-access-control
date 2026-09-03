"""5-point similarity-transform alignment to the standard 112x112 ArcFace
template. This is the reference landmark layout used across the ArcFace/
InsightFace ecosystem (left_eye, right_eye, nose, left_mouth, right_mouth).
"""

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

ALIGNED_SIZE = 112


def align_face(image_bgr: NDArray[np.uint8], landmarks: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Warp image_bgr so `landmarks` (5x2) map onto ARCFACE_TEMPLATE_112."""
    if landmarks.shape != (5, 2):
        raise ValueError(f"expected landmarks shape (5, 2), got {landmarks.shape}")

    transform, _ = cv2.estimateAffinePartial2D(landmarks, ARCFACE_TEMPLATE_112, method=cv2.LMEDS)
    if transform is None:
        raise ValueError("could not estimate similarity transform from landmarks")

    warped = cv2.warpAffine(image_bgr, transform, (ALIGNED_SIZE, ALIGNED_SIZE), borderValue=0.0)
    return cast(NDArray[np.uint8], warped)
