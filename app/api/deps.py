"""FastAPI dependency providers. Routes depend on these via `Depends(...)`,
which is what makes them swappable/mockable in tests (spec SWE requirement)
-- a test overrides `app.dependency_overrides[get_detector]` with a mock
instead of loading real model weights.
"""

import hmac
from collections.abc import Iterator
from functools import lru_cache

from fastapi import Header, HTTPException
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.crypto import EmbeddingCipher
from app.db.session import make_engine, make_session_factory
from app.detection.base import Detector
from app.detection.retinaface_detector import RetinaFaceDetector
from app.embedding.arcface_embedder import ArcFaceEmbedder
from app.embedding.base import Embedder
from app.liveness.base import LivenessDetector
from app.liveness.minifasnet_detector import MiniFASNetLivenessDetector
from app.mask.base import MaskDetector
from app.mask.onnx_mask_detector import OnnxMaskDetector
from app.matching.faiss_index import FaceIndex


@lru_cache
def get_detector() -> Detector:
    return RetinaFaceDetector()


@lru_cache
def get_embedder() -> Embedder:
    return ArcFaceEmbedder()


@lru_cache
def get_cipher() -> EmbeddingCipher:
    return EmbeddingCipher(get_settings().secret_key)


@lru_cache
def get_face_index() -> FaceIndex:
    return FaceIndex(dim=get_embedder().dim)


@lru_cache
def get_liveness() -> LivenessDetector:
    return MiniFASNetLivenessDetector(get_settings().model_dir)


@lru_cache
def get_mask_detector() -> MaskDetector:
    return OnnxMaskDetector(get_settings().model_dir)


@lru_cache
def get_engine() -> Engine:
    return make_engine(get_settings().database_url)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return make_session_factory(get_engine())


def get_db() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def require_enroll_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Gate for /enroll, /identities, /logs and /attendance -- without this,
    anyone with network access to the API could register themselves as a
    trusted identity, or read names and access history. Compared with
    hmac.compare_digest to avoid a timing side-channel on the key.
    """
    expected = get_settings().enroll_api_key
    if x_api_key is None or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")
