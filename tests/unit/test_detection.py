import numpy as np

from app.detection.base import Detector, FaceDetection


class MockDetector:
    """Satisfies the Detector protocol without loading real weights."""

    def detect(self, image_bgr: np.ndarray) -> list[FaceDetection]:
        return [
            FaceDetection(
                bbox=(10.0, 10.0, 100.0, 100.0),
                confidence=0.99,
                landmarks=np.zeros((5, 2), dtype=np.float32),
            )
        ]


def test_mock_detector_satisfies_protocol() -> None:
    detector: Detector = MockDetector()
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    detections = detector.detect(image)

    assert len(detections) == 1
    detection = detections[0]
    assert len(detection.bbox) == 4
    assert 0.0 <= detection.confidence <= 1.0
    assert detection.landmarks.shape == (5, 2)


def test_face_detection_is_frozen() -> None:
    detection = FaceDetection(
        bbox=(0.0, 0.0, 1.0, 1.0),
        confidence=1.0,
        landmarks=np.zeros((5, 2), dtype=np.float32),
    )
    try:
        detection.confidence = 0.5  # type: ignore[misc]
        raise AssertionError("FaceDetection should be immutable")
    except AttributeError:
        pass
