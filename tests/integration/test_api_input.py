"""How the API handles unusable input. The models are replaced by stand-ins, so this needs no photos."""

import time
from collections.abc import Iterator
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.deps import get_detector, get_embedder, get_liveness, get_mask_detector
from app.api.main import _mark_attendance, app
from app.db.models import AttendanceLog, Base, Identity
from app.detection.base import FaceDetection
from app.liveness.base import LivenessResult
from app.mask.base import MaskResult

PHOTO = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
KEY = {"X-API-Key": "test-enroll-api-key"}  # matches conftest.py's ENROLL_API_KEY


class _Models:
    """One object standing in for the detector, embedder, liveness and mask models."""

    faces = 1
    clear = True

    def detect(self, image):  # type: ignore[no-untyped-def]
        face = FaceDetection(bbox=(0, 0, 8, 8), confidence=0.9, landmarks=np.zeros((5, 2), np.float32))
        return [face] * self.faces

    def embed(self, image, landmarks):  # type: ignore[no-untyped-def]
        if not self.clear:
            raise ValueError("could not estimate similarity transform from landmarks")
        return np.eye(1, 512, dtype=np.float32)[0]


class _Live:
    def check(self, image, bbox):  # type: ignore[no-untyped-def]
        return LivenessResult(is_live=True, score=0.9)


class _NoMask:
    def check(self, image, bbox):  # type: ignore[no-untyped-def]
        return MaskResult(has_mask=False, score=0.9)


@pytest.fixture
def models() -> Iterator[_Models]:
    models = _Models()
    stand_ins = {
        get_detector: models,
        get_embedder: models,
        get_liveness: _Live(),
        get_mask_detector: _NoMask(),
    }
    app.dependency_overrides.update({dep: (lambda m=m: m) for dep, m in stand_ins.items()})
    yield models
    for dep in stand_ins:
        app.dependency_overrides.pop(dep)


def _enroll(client: TestClient, name: str, photo: bytes = PHOTO) -> int:
    files = [("files", ("a.png", photo))]
    return client.post("/enroll", params={"name": name}, files=files, headers=KEY).status_code


def _verify(client: TestClient, photo: bytes = PHOTO) -> int:
    return client.post("/verify", files={"file": ("a.png", photo)}).status_code


def test_unusable_uploads_are_refused_not_server_errors(models: _Models) -> None:
    with TestClient(app) as client:
        assert (_enroll(client, "empty", b""), _verify(client, b"")) == (400, 400)
        models.clear = False
        assert (_enroll(client, "blurred"), _verify(client)) == (400, 400)


def test_a_photo_with_two_people_enrolls_nobody(models: _Models) -> None:
    models.faces = 2
    with TestClient(app) as client:
        assert _enroll(client, "ambiguous") == 400
        assert "ambiguous" not in {row["name"] for row in client.get("/identities", headers=KEY).json()}


@pytest.mark.parametrize("limit", [-1, 0, 501])
def test_list_limits_are_bounded(limit: int) -> None:
    with TestClient(app) as client:
        assert client.get("/logs", params={"limit": limit}, headers=KEY).status_code == 422
        assert client.get("/eval", params={"limit": limit}).status_code == 422


@pytest.mark.parametrize("path", ["/identities", "/logs", "/attendance"])
def test_names_and_access_history_need_the_key(path: str) -> None:
    with TestClient(app) as client:
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get(path, headers=KEY).status_code == 200


def test_an_evening_visit_counts_for_that_day(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "America/Toronto")
    time.tzset()
    try:
        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            person = Identity(name="evening")
            db.add(person)
            db.flush()
            seen_at = datetime(2026, 12, 2, 1, 30, tzinfo=timezone.utc)  # 20:30 on 1 December in Toronto
            _mark_attendance(db, person, seen_at)
            assert db.query(AttendanceLog).one().date == "2026-12-01"
    finally:
        monkeypatch.undo()
        time.tzset()
