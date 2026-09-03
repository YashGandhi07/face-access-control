"""Wraps a pretrained ONNX mask classifier (MobileNetV2 transfer-learning
head, MIT-licensed, from https://github.com/Miura55/deeplearning-face-mask-detection)
with the exact preprocessing its author's own inference script uses -- see
ENGINEERING_NOTES.md for why this model was chosen.

Weights auto-download on first use (~10MB) into `model_dir`, same pattern
as MiniFASNet and buffalo_l.

Validated against this project's own real (unmasked) sample photos through
the actual detect -> crop -> classify path: predicts "No Mask" at
97.7-99.9% confidence on all of them (see tests/unit/test_mask.py's
regression fixture note). The true-positive case (an actual masked face) is
NOT validated on this camera/lighting yet -- no masked photos exist in this
project's sample set. Treat `MaskResult.has_mask` with the same caution
this project applies to liveness: measured to be sane on known negatives,
not yet proven on positives from this specific setup.
"""

from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from app.mask.base import MaskResult

_WEIGHTS_URL = (
    "https://raw.githubusercontent.com/Miura55/deeplearning-face-mask-detection"
    "/master/detector/face_mask_detector.onnx"
)
_WEIGHTS_FILENAME = "face_mask_detector.onnx"
_INPUT_SIZE = 224
# ImageNet mean/std, reversed to BGR order since the crop is BGR (cv2
# convention) -- matches the upstream project's own preprocess() exactly.
_MEAN_BGR = np.array([0.406, 0.456, 0.485], dtype=np.float32)
_STD_BGR = np.array([0.225, 0.224, 0.229], dtype=np.float32)
_BBOX_MARGIN = 15  # px, matches the upstream script's face-crop padding


def _ensure_weights(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / _WEIGHTS_FILENAME
    if not path.exists():
        with urlopen(_WEIGHTS_URL) as response:
            path.write_bytes(response.read())
    return path


class OnnxMaskDetector:
    def __init__(self, model_dir: Path) -> None:
        weights_path = _ensure_weights(model_dir)
        self._session = ort.InferenceSession(
            str(weights_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name

    def check(
        self, image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> MaskResult:
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, int(x1) - _BBOX_MARGIN)
        y1 = max(0, int(y1) - _BBOX_MARGIN)
        x2 = min(w - 1, int(x2) + _BBOX_MARGIN)
        y2 = min(h - 1, int(y2) + _BBOX_MARGIN)

        crop = image_bgr[y1:y2, x1:x2]
        blob = self._preprocess(crop)

        logits = self._session.run(None, {self._input_name: blob})[0][0]
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()

        # model's own class order: 0 = "Mask", 1 = "No Mask" (see
        # https://github.com/Miura55/deeplearning-face-mask-detection/blob/master/detect_mask.py)
        mask_prob = float(probs[0])
        has_mask = mask_prob >= 0.5
        score = mask_prob if has_mask else float(probs[1])
        return MaskResult(has_mask=has_mask, score=score)

    @staticmethod
    def _preprocess(crop_bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
        resized = cv2.resize(crop_bgr, (_INPUT_SIZE, _INPUT_SIZE)).astype(np.float32)
        normalized = (resized / 255.0 - _MEAN_BGR) / _STD_BGR
        chw = np.transpose(normalized, (2, 0, 1))
        return chw[None].astype(np.float32)
