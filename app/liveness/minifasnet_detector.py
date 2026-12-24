"""Wraps the vendored MiniFASNet architecture (app/liveness/_vendor) with
weight loading, the official crop preprocessing, and the same two-model
ensemble the upstream project uses
(https://github.com/minivision-ai/Silent-Face-Anti-Spoofing).

Weights auto-download from the source repo on first use (~1.8MB each,
Apache-2.0 licensed) into `model_dir`, same pattern as buffalo_l.

IMPORTANT per FACE_DETECTION.md section 4: this is a pretrained model with
distribution shift against this project's actual camera/lighting -- its
presentation-attack catch rate has NOT been measured on this hardware yet.
Do not treat `LivenessResult.is_live` as trustworthy until that
measurement exists.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as torch_functional
from numpy.typing import NDArray

from app.liveness._vendor.crop_image import CropImage
from app.liveness._vendor.minifasnet import MiniFASNetV1SE, MiniFASNetV2
from app.liveness.base import LivenessResult

_WEIGHTS_BASE_URL = (
    "https://raw.githubusercontent.com/minivision-ai/Silent-Face-Anti-Spoofing/master/resources/anti_spoof_models"
)
# (filename, crop scale factor, model constructor) -- mirrors the upstream
# project's own resources/anti_spoof_models directory contents.
_MODEL_SPECS: list[tuple[str, float, Callable[..., torch.nn.Module]]] = [
    ("2.7_80x80_MiniFASNetV2.pth", 2.7, MiniFASNetV2),
    ("4_0_0_80x80_MiniFASNetV1SE.pth", 4.0, MiniFASNetV1SE),
]
_WEIGHTS_SHA256 = {
    "2.7_80x80_MiniFASNetV2.pth": "a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0",
    "4_0_0_80x80_MiniFASNetV1SE.pth": "84ee1d37d96894d5e82de5a57df044ef80a58be2b218b5ed7cdfd875ec2f5990",
}
_INPUT_SIZE = 80
_CONV6_KERNEL = ((_INPUT_SIZE + 15) // 16, (_INPUT_SIZE + 15) // 16)


def _ensure_weights(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename, _, _ in _MODEL_SPECS:
        path = model_dir / filename
        if path.exists():
            _verify_weights(filename, path.read_bytes())
            continue
        with urlopen(f"{_WEIGHTS_BASE_URL}/{filename}") as response:
            weights = response.read()
        _verify_weights(filename, weights)
        path.write_bytes(weights)


def _verify_weights(filename: str, weights: bytes) -> None:
    if hashlib.sha256(weights).hexdigest() != _WEIGHTS_SHA256[filename]:
        raise RuntimeError(f"{filename} does not match its pinned SHA-256; refusing to load it")


def _load_state_dict(model: torch.nn.Module, path: Path) -> None:
    # These checkpoints predate PyTorch's zip format, which weights_only=True
    # rejects. Unpickling can run code, so only hash-verified files get here.
    state_dict = torch.load(path, map_location="cpu", weights_only=False)
    first_key = next(iter(state_dict))
    if first_key.startswith("module."):
        state_dict = {k[len("module.") :]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)


class MiniFASNetLivenessDetector:
    def __init__(self, model_dir: Path) -> None:
        _ensure_weights(model_dir)
        self._crop = CropImage()
        self._models: list[tuple[float, torch.nn.Module]] = []
        for filename, scale, ctor in _MODEL_SPECS:
            model = ctor(conv6_kernel=_CONV6_KERNEL)
            _load_state_dict(model, model_dir / filename)
            model.eval()
            self._models.append((scale, model))

    def check(
        self, image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> LivenessResult:
        x1, y1, x2, y2 = bbox
        box = [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]

        prediction = np.zeros((1, 3), dtype=np.float32)
        for scale, model in self._models:
            crop = self._crop.crop(
                org_img=image_bgr, bbox=box, scale=scale, out_w=_INPUT_SIZE, out_h=_INPUT_SIZE, crop=True
            )
            # NOT divided by 255 -- the upstream project's own ToTensor for
            # ndarray input skips normalization ("backward compatibility",
            # per its source comment), so the pretrained weights expect raw
            # [0, 255] float values, not [0, 1]. Verified against the
            # official repo's own sample images: dividing by 255 here
            # silently flips every prediction to the wrong class.
            tensor = torch.from_numpy(crop.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                logits = model(tensor)
                probs = torch_functional.softmax(logits, dim=1).numpy()
            prediction += probs

        label = int(np.argmax(prediction))
        score = float(prediction[0][label] / len(self._models))
        return LivenessResult(is_live=(label == 1), score=score)
