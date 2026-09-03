"""Orchestrates one frame through detect -> liveness -> align+embed -> match
-> decision. Alignment isn't timed separately from embedding -- it's a
cheap geometric transform inside Embedder.embed, not a model inference in
its own right, so the spec's "every model inference wrapped with latency
logging" applies to it as part of the embed stage.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from app.detection.base import Detector
from app.embedding.base import Embedder
from app.liveness.base import LivenessDetector
from app.mask.base import MaskDetector
from app.matching.faiss_index import FaceIndex


@dataclass(frozen=True)
class FaceResult:
    bbox: tuple[float, float, float, float]
    matched_name: str | None
    score: float
    decision: str  # "granted" | "denied"
    is_live: bool
    liveness_score: float
    has_mask: bool
    mask_score: float
    # 5-point landmarks (left_eye, right_eye, nose, left_mouth, right_mouth)
    # -- exposed so callers can track movement across frames for active
    # liveness (see app/pipeline/active_liveness.py), not used internally.
    landmarks: NDArray[np.float32]


@dataclass(frozen=True)
class PipelineResult:
    faces: list[FaceResult]
    stage_latencies_ms: dict[
        str, float
    ]  # detect, liveness, mask, embed, match -- summed across all faces in frame


class FacePipeline:
    """`mask` is a required stage (not something callers bolt on
    separately) so that every entrypoint that grants access -- the /verify
    API, the live camera loop, and the single-shot unlock scripts -- shares
    one mask-aware FaceResult instead of each having to remember to call a
    mask detector on its own. See app/pipeline/policy.py: is_owner_recognized
    denies on has_mask the same way it denies on a failed liveness check.
    """

    def __init__(
        self,
        detector: Detector,
        liveness: LivenessDetector,
        mask: MaskDetector,
        embedder: Embedder,
        index: FaceIndex,
        match_threshold: float,
    ) -> None:
        self._detector = detector
        self._liveness = liveness
        self._mask = mask
        self._embedder = embedder
        self._index = index
        self._match_threshold = match_threshold

    def process_frame(self, frame_bgr: NDArray[np.uint8]) -> PipelineResult:
        latencies = {"detect": 0.0, "liveness": 0.0, "mask": 0.0, "embed": 0.0, "match": 0.0}

        start = perf_counter()
        detections = self._detector.detect(frame_bgr)
        latencies["detect"] = (perf_counter() - start) * 1000

        faces = []
        for detection in detections:
            start = perf_counter()
            liveness_result = self._liveness.check(frame_bgr, detection.bbox)
            latencies["liveness"] += (perf_counter() - start) * 1000

            start = perf_counter()
            mask_result = self._mask.check(frame_bgr, detection.bbox)
            latencies["mask"] += (perf_counter() - start) * 1000

            start = perf_counter()
            embedding = self._embedder.embed(frame_bgr, detection.landmarks)
            latencies["embed"] += (perf_counter() - start) * 1000

            start = perf_counter()
            matches = self._index.search(embedding, k=1)
            latencies["match"] += (perf_counter() - start) * 1000

            matched_name = matches[0][0] if matches else None
            score = matches[0][1] if matches else -2.0
            decision = "granted" if score >= self._match_threshold else "denied"

            faces.append(
                FaceResult(
                    bbox=detection.bbox,
                    matched_name=matched_name,
                    score=score,
                    decision=decision,
                    is_live=liveness_result.is_live,
                    liveness_score=liveness_result.score,
                    has_mask=mask_result.has_mask,
                    mask_score=mask_result.score,
                    landmarks=detection.landmarks,
                )
            )

        return PipelineResult(faces=faces, stage_latencies_ms=latencies)
