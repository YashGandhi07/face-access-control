"""YOLOv8-face detector via ultralytics.

Unlike buffalo_l, there's no official auto-downloaded face weights bundled
with ultralytics -- this expects a face-finetuned checkpoint (e.g.
yolov8n-face.pt) already placed at `weights_path`. See
app/detection/README_YOLO_WEIGHTS.md for where to get one.

YOLO's box-only output has no landmarks in the base model, so this returns
detections with a zero-filled landmarks array -- it cannot feed the
alignment step directly, which is precisely the tradeoff benchmark.py is
meant to surface (speed vs. landmark availability), not paper over.
"""

from typing import cast

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.engine.results import Results

from app.detection.base import FaceDetection


class YoloFaceDetector:
    def __init__(self, weights_path: str) -> None:
        self._model = YOLO(weights_path)

    def detect(self, image_bgr: NDArray[np.uint8]) -> list[FaceDetection]:
        results = cast(list[Results], self._model.predict(image_bgr, verbose=False))
        detections: list[FaceDetection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[i].tolist())
                detections.append(
                    FaceDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(boxes.conf[i]),
                        landmarks=np.zeros((5, 2), dtype=np.float32),
                    )
                )
        return detections
