"""RetinaFace detector via InsightFace's buffalo_l pack.

Runs through onnxruntime. On this machine (Apple Silicon, no CUDA) that
means the CoreMLExecutionProvider, with CPUExecutionProvider as a fallback
-- InsightFace's own ctx_id>=0 path assumes CUDA and silently falls back to
CPU on a Mac, which would make the benchmark numbers understate what this
hardware can actually do. On first use, buffalo_l downloads (~350MB) to
~/.insightface.
"""

import numpy as np
from insightface.app import FaceAnalysis
from numpy.typing import NDArray

from app.detection.base import FaceDetection
from app.onnx_providers import available_providers


class RetinaFaceDetector:
    def __init__(self, det_size: tuple[int, int] = (640, 640)) -> None:
        # "detection" module only -- we don't want buffalo_l's bundled
        # recognition/genderage models loaded for a detection-only benchmark
        self._app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection"],
            providers=available_providers(),
        )
        self._app.prepare(ctx_id=0, det_size=det_size)

    def detect(self, image_bgr: NDArray[np.uint8]) -> list[FaceDetection]:
        faces = self._app.get(image_bgr)
        return [
            FaceDetection(
                bbox=(float(f.bbox[0]), float(f.bbox[1]), float(f.bbox[2]), float(f.bbox[3])),
                confidence=float(f.det_score),
                landmarks=np.asarray(f.kps, dtype=np.float32),
            )
            for f in faces
        ]
