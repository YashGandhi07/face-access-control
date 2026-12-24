"""Pretrained ArcFace embedder (InsightFace buffalo_l, ResNet100 backbone,
trained on MS1MV3/Glint360K).

Per FACE_DETECTION.md section 3: the enrolled population (50-500 users) has
no per-user labeled dataset yet, so fine-tuning isn't justified -- this
starts pretrained-only. Revisit fine-tuning once real enrollment images
exist (see app/embedding/README.md for what that would take).

Feeds app/alignment's align_face output directly to the recognition
backbone's get_feat -- not through face detection again, which isn't built
to find faces in an already tightly-cropped, centered image (see
app/alignment/eval_alignment.py for where this was verified).
"""

import numpy as np
from insightface.app import FaceAnalysis
from numpy.typing import NDArray

from app.alignment.align import align_face
from app.onnx_providers import available_providers

EMBEDDING_DIM = 512  # buffalo_l's w600k_r50 recognition output size


class ArcFaceEmbedder:
    dim = EMBEDDING_DIM

    def __init__(self) -> None:
        # InsightFace's FaceAnalysis unconditionally requires a detection
        # model to be loaded (asserts on it in __init__), even though this
        # class never calls detection through it -- app.detection already
        # owns detection, this only uses the recognition backbone's get_feat.
        self._app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=available_providers(),
        )
        self._app.prepare(ctx_id=0, det_size=(640, 640))

    def embed(
        self, image_bgr: NDArray[np.uint8], landmarks: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        crop = align_face(image_bgr, landmarks)
        return self.embed_aligned(crop)

    def embed_aligned(self, aligned_crop_bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Same as embed(), but skips align_face() -- for callers that
        already have a 112x112 aligned crop (e.g. app/security's
        adversarial-attack eval, which perturbs the aligned crop directly
        and needs to feed the exact perturbed pixels to the real backbone
        without re-aligning them).
        """
        rec = self._app.models["recognition"]
        feat = rec.get_feat(aligned_crop_bgr).flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm == 0.0:
            raise ValueError("embedding norm is zero -- degenerate input crop")
        return feat / norm
