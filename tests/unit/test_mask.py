"""Mask detector: MobileNetV2-based ONNX classifier, MIT-licensed
(https://github.com/Miura55/deeplearning-face-mask-detection). Uses real
weights (auto-downloaded on first run) against real face fixtures -- not
mocked, since a mock would hide a preprocessing bug the same way one would
for liveness (see test_liveness.py).

No masked-face fixture exists in this project yet (see
app/mask/onnx_mask_detector.py's docstring), so this only validates the
known-negative case: real unmasked faces should score confidently as
"No Mask". That's a real, if partial, correctness check -- a broken
preprocessing pipeline (wrong channel order, wrong input size, wrong
normalization) would very likely fail even this.
"""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from app.detection.retinaface_detector import RetinaFaceDetector
from app.mask.base import MaskDetector, MaskResult
from app.mask.onnx_mask_detector import OnnxMaskDetector

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class MockMaskDetector:
    """Satisfies the MaskDetector protocol without loading real weights."""

    def check(
        self, image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> MaskResult:
        return MaskResult(has_mask=False, score=0.99)


def test_mock_mask_detector_satisfies_protocol() -> None:
    detector: MaskDetector = MockMaskDetector()
    img = cv2.imread(str(FIXTURES_DIR / "minifasnet_sample_real.jpg"))

    result = detector.check(img, (0.0, 0.0, 1.0, 1.0))

    assert result.has_mask is False


def test_onnx_mask_detector_correctly_classifies_unmasked_face() -> None:
    detector = RetinaFaceDetector()
    mask_detector = OnnxMaskDetector(Path("models"))
    img = cv2.imread(str(FIXTURES_DIR / "minifasnet_sample_real.jpg"))

    detections = detector.detect(img)
    assert detections, "expected a face in the fixture image"

    result = mask_detector.check(img, detections[0].bbox)

    assert result.has_mask is False
    assert result.score > 0.9
