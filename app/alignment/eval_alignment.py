"""Quantifies alignment's effect on verification accuracy: WITH vs WITHOUT
alignment, on a small held-out pair set.

Expects sample_images/ laid out as one subdirectory per identity, >=2 images
each, e.g.:
    sample_images/alice/1.jpg
    sample_images/alice/2.jpg
    sample_images/bob/1.jpg
    sample_images/bob/2.jpg
Needs >=2 identities to form unenrolled pairs. This is intentionally
illustrative on a tiny local set -- it is NOT the spec's required
genuine/unenrolled/open-set eval protocol (that lives in app/matching once
real enrollment data exists), it only isolates alignment's contribution.

Uses InsightFace's bundled ArcFace recognition model purely as the
measurement tool here, not as "the embedding module." Detection runs once
per image to get a bbox + landmarks; the recognition backbone's get_feat is
then called directly on either a naive bbox crop (WITHOUT) or this
project's align_face output (WITH) -- NOT by re-running detection on the
aligned 112x112 crop, which RetinaFace isn't built to find faces in (a
tightly-cropped, already-centered face doesn't look like a natural scene to
a detector tuned for locating faces within a wider image).

Run: python -m app.alignment.eval_alignment
"""

import sys
from itertools import combinations
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from numpy.typing import NDArray

from app.alignment.align import ALIGNED_SIZE, align_face

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_images"


def _load_identities(sample_dir: Path) -> dict[str, list[NDArray[np.uint8]]]:
    identities: dict[str, list[NDArray[np.uint8]]] = {}
    for identity_dir in sorted(p for p in sample_dir.iterdir() if p.is_dir()):
        images: list[NDArray[np.uint8]] = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for path in sorted(identity_dir.glob(ext)):
                img = cast(NDArray[np.uint8] | None, cv2.imread(str(path)))
                if img is not None:
                    images.append(img)
        if len(images) >= 2:
            identities[identity_dir.name] = images
    return identities


def _cosine(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _naive_crop(
    image_bgr: NDArray[np.uint8], bbox: tuple[float, float, float, float]
) -> NDArray[np.uint8] | None:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (max(0, int(v)) for v in bbox)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = image_bgr[y1:y2, x1:x2]
    return cast(NDArray[np.uint8], cv2.resize(crop, (ALIGNED_SIZE, ALIGNED_SIZE)))


def _embed(
    app: FaceAnalysis, image_bgr: NDArray[np.uint8], use_alignment: bool
) -> NDArray[np.float32] | None:
    faces = app.get(image_bgr)
    if not faces:
        return None
    face = faces[0]

    if use_alignment:
        crop = align_face(image_bgr, np.asarray(face.kps, dtype=np.float32))
    else:
        x1, y1, x2, y2 = (float(v) for v in face.bbox)
        naive_crop = _naive_crop(image_bgr, (x1, y1, x2, y2))
        if naive_crop is None:
            return None
        crop = naive_crop

    rec = app.models["recognition"]
    feat = rec.get_feat(crop).flatten().astype(np.float32)
    return cast(NDArray[np.float32], feat / np.linalg.norm(feat))


def _accuracy_at_best_threshold(genuine: list[float], unenrolled: list[float]) -> float:
    candidates = sorted(set(genuine) | set(unenrolled))
    best = 0.0
    for t in candidates:
        correct = sum(1 for s in genuine if s >= t) + sum(1 for s in unenrolled if s < t)
        best = max(best, correct / (len(genuine) + len(unenrolled)))
    return best


def _run(app: FaceAnalysis, identities: dict[str, list[NDArray[np.uint8]]], use_alignment: bool) -> float:
    embeddings: dict[str, list[NDArray[np.float32]]] = {}
    for name, images in identities.items():
        embs = [e for img in images if (e := _embed(app, img, use_alignment)) is not None]
        if len(embs) >= 2:
            embeddings[name] = embs

    genuine = [
        _cosine(a, b)
        for embs in embeddings.values()
        for a, b in combinations(embs, 2)
    ]
    names = list(embeddings.keys())
    unenrolled = [
        _cosine(a, b)
        for i, j in combinations(range(len(names)), 2)
        for a in embeddings[names[i]]
        for b in embeddings[names[j]]
    ]

    if not genuine or not unenrolled:
        raise ValueError("need >=2 identities with >=2 usable images each")

    return _accuracy_at_best_threshold(genuine, unenrolled)


def main() -> None:
    identities = _load_identities(SAMPLE_DIR)
    if len(identities) < 2:
        print(
            f"Need >=2 identity subdirectories with >=2 images each under {SAMPLE_DIR} "
            "(e.g. sample_images/alice/1.jpg, sample_images/alice/2.jpg, sample_images/bob/...).",
            file=sys.stderr,
        )
        sys.exit(1)

    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    acc_without = _run(app, identities, use_alignment=False)
    acc_with = _run(app, identities, use_alignment=True)

    print(f"Identities: {list(identities.keys())}")
    print(f"Verification accuracy WITHOUT alignment: {acc_without:.4f}")
    print(f"Verification accuracy WITH alignment:    {acc_with:.4f}")
    print(f"Delta: {acc_with - acc_without:+.4f}")


if __name__ == "__main__":
    main()
