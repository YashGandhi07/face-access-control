"""Benchmarks RetinaFace vs YOLOv8-face on this machine: latency (p50/p95)
and detection count, over the sample images in sample_images/.

This produces the actual numbers the spec requires before picking a default
detector -- not a guess. Run: python -m app.detection.benchmark
"""

import statistics
import sys
import time
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from app.config import get_settings
from app.detection.base import Detector, FaceDetection

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_images"


def _load_images(sample_dir: Path) -> list[NDArray[np.uint8]]:
    paths = sorted([*sample_dir.glob("*.jpg"), *sample_dir.glob("*.png"), *sample_dir.glob("*.jpeg")])
    images = [cast(NDArray[np.uint8] | None, cv2.imread(str(p))) for p in paths]
    return [img for img in images if img is not None]


def _time_detector(detector: Detector, images: list[NDArray[np.uint8]], warmup: int = 1) -> dict[str, float]:
    for img in images[:warmup]:
        detector.detect(img)

    latencies_ms: list[float] = []
    total_faces = 0
    for img in images:
        start = time.perf_counter()
        detections: list[FaceDetection] = detector.detect(img)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        total_faces += len(detections)

    latencies_ms.sort()
    p50 = statistics.median(latencies_ms)
    p95_index = min(len(latencies_ms) - 1, int(round(0.95 * (len(latencies_ms) - 1))))
    p95 = latencies_ms[p95_index]
    return {"p50_ms": p50, "p95_ms": p95, "total_faces": total_faces, "n_images": len(images)}


def main() -> None:
    images = _load_images(SAMPLE_DIR)
    if not images:
        print(
            f"No images found in {SAMPLE_DIR}. Add a few .jpg/.png face photos there "
            "before running the benchmark.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Benchmarking on {len(images)} image(s) from {SAMPLE_DIR}\n")

    from app.detection.retinaface_detector import RetinaFaceDetector

    retinaface = RetinaFaceDetector()
    retinaface_stats = _time_detector(retinaface, images)
    print(f"RetinaFace (buffalo_l): {retinaface_stats}")

    settings = get_settings()
    yolo_weights = settings.model_dir / "yolov8n-face.pt"
    if yolo_weights.exists():
        from app.detection.yolo_detector import YoloFaceDetector

        yolo = YoloFaceDetector(str(yolo_weights))
        yolo_stats = _time_detector(yolo, images)
        print(f"YOLOv8-face: {yolo_stats}")
    else:
        print(
            f"Skipping YOLOv8-face: no weights at {yolo_weights} "
            "(see app/detection/README_YOLO_WEIGHTS.md)"
        )


if __name__ == "__main__":
    main()
