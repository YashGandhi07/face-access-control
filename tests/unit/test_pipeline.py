import numpy as np
from numpy.typing import NDArray

from app.detection.base import FaceDetection
from app.liveness.base import LivenessResult
from app.mask.base import MaskResult
from app.matching.faiss_index import FaceIndex
from app.pipeline.orchestrator import FacePipeline


class MockDetector:
    def detect(self, image_bgr: NDArray[np.uint8]) -> list[FaceDetection]:
        return [
            FaceDetection(
                bbox=(10.0, 10.0, 100.0, 100.0),
                confidence=0.99,
                landmarks=np.zeros((5, 2), dtype=np.float32),
            )
        ]


class MockLiveness:
    def __init__(self, is_live: bool = True) -> None:
        self._is_live = is_live

    def check(
        self, image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> LivenessResult:
        return LivenessResult(is_live=self._is_live, score=0.95)


class MockMask:
    def __init__(self, has_mask: bool = False) -> None:
        self._has_mask = has_mask

    def check(
        self, image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> MaskResult:
        return MaskResult(has_mask=self._has_mask, score=0.95)


class MockEmbedder:
    dim = 4

    def __init__(self, vector: NDArray[np.float32]) -> None:
        self._vector = vector

    def embed(
        self, image_bgr: NDArray[np.uint8], landmarks: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        return self._vector


def _unit(vec: list[float]) -> NDArray[np.float32]:
    arr = np.array(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_process_frame_grants_above_threshold() -> None:
    index = FaceIndex(dim=4)
    index.add("alice", _unit([1.0, 0.0, 0.0, 0.0]))

    pipeline = FacePipeline(
        detector=MockDetector(),
        liveness=MockLiveness(is_live=True),
        mask=MockMask(),
        embedder=MockEmbedder(_unit([1.0, 0.0, 0.0, 0.0])),
        index=index,
        match_threshold=0.5,
    )

    result = pipeline.process_frame(np.zeros((200, 200, 3), dtype=np.uint8))

    assert len(result.faces) == 1
    face = result.faces[0]
    assert face.matched_name == "alice"
    assert face.decision == "granted"
    assert face.is_live is True
    assert set(result.stage_latencies_ms) == {"detect", "liveness", "mask", "embed", "match"}


def test_process_frame_denies_below_threshold() -> None:
    index = FaceIndex(dim=4)
    index.add("alice", _unit([1.0, 0.0, 0.0, 0.0]))

    pipeline = FacePipeline(
        detector=MockDetector(),
        liveness=MockLiveness(is_live=True),
        mask=MockMask(),
        embedder=MockEmbedder(_unit([0.0, 1.0, 0.0, 0.0])),  # orthogonal -> score ~0
        index=index,
        match_threshold=0.5,
    )

    result = pipeline.process_frame(np.zeros((200, 200, 3), dtype=np.uint8))

    assert result.faces[0].decision == "denied"


def test_process_frame_with_empty_index_denies() -> None:
    pipeline = FacePipeline(
        detector=MockDetector(),
        liveness=MockLiveness(is_live=True),
        mask=MockMask(),
        embedder=MockEmbedder(_unit([1.0, 0.0, 0.0, 0.0])),
        index=FaceIndex(dim=4),
        match_threshold=0.5,
    )

    result = pipeline.process_frame(np.zeros((200, 200, 3), dtype=np.uint8))

    assert result.faces[0].matched_name is None
    assert result.faces[0].decision == "denied"


def test_process_frame_reports_liveness_verdict() -> None:
    index = FaceIndex(dim=4)
    index.add("alice", _unit([1.0, 0.0, 0.0, 0.0]))

    pipeline = FacePipeline(
        detector=MockDetector(),
        liveness=MockLiveness(is_live=False),
        mask=MockMask(),
        embedder=MockEmbedder(_unit([1.0, 0.0, 0.0, 0.0])),
        index=index,
        match_threshold=0.5,
    )

    result = pipeline.process_frame(np.zeros((200, 200, 3), dtype=np.uint8))

    # liveness doesn't gate the decision (see app/api/main.py docstring),
    # but the verdict must still be reported accurately
    assert result.faces[0].is_live is False
    assert result.faces[0].decision == "granted"
