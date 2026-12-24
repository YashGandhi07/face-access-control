"""Regression test for a real bug this project found: the vendored
MiniFASNet's ToTensor skips /255 normalization for numpy input, so feeding
it [0, 1]-scaled data (the obvious, standard thing to do) silently and
confidently flips every prediction to the wrong class. See
app/liveness/minifasnet_detector.py.

Uses real weights (auto-downloaded on first run) against the model's own
official sample images -- not mocked, because the whole point is to catch
a preprocessing regression that a mock would hide.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from app.detection.retinaface_detector import RetinaFaceDetector
from app.liveness.base import LivenessDetector, LivenessResult
from app.liveness.minifasnet_detector import MiniFASNetLivenessDetector

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class MockLivenessDetector:
    """Satisfies the LivenessDetector protocol without loading real weights."""

    def check(
        self, image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> LivenessResult:
        return LivenessResult(is_live=True, score=0.99)


def test_mock_liveness_detector_satisfies_protocol() -> None:
    detector: LivenessDetector = MockLivenessDetector()
    img = cv2.imread(str(FIXTURES_DIR / "minifasnet_sample_real.jpg"))

    result = detector.check(img, (0.0, 0.0, 1.0, 1.0))

    assert result.is_live is True


def test_minifasnet_correctly_classifies_official_real_sample() -> None:
    detector = RetinaFaceDetector()
    liveness = MiniFASNetLivenessDetector(Path("models"))
    img = cv2.imread(str(FIXTURES_DIR / "minifasnet_sample_real.jpg"))

    detections = detector.detect(img)
    assert detections, "expected a face in the fixture image"

    result = liveness.check(img, detections[0].bbox)

    assert result.is_live is True
    assert result.score > 0.9


def test_minifasnet_correctly_classifies_official_spoof_sample() -> None:
    detector = RetinaFaceDetector()
    liveness = MiniFASNetLivenessDetector(Path("models"))
    img = cv2.imread(str(FIXTURES_DIR / "minifasnet_sample_spoof.jpg"))

    detections = detector.detect(img)
    assert detections, "expected a face in the fixture image"

    result = liveness.check(img, detections[0].bbox)

    assert result.is_live is False


def test_minifasnet_refuses_weights_that_do_not_match_the_pinned_hash(tmp_path: Path) -> None:
    (tmp_path / "2.7_80x80_MiniFASNetV2.pth").write_bytes(b"not the published checkpoint")

    with pytest.raises(RuntimeError, match="pinned SHA-256"):
        MiniFASNetLivenessDetector(tmp_path)
