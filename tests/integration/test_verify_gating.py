"""/verify gates on liveness and mask BEFORE the match score -- a failed
liveness check or a detected mask denies access regardless of how well the
face matches an enrolled identity (see app/api/main.py's verify() gating
comment). This uses the real detect/embed/match pipeline against
sample_images/ (same fixtures as test_enroll_verify.py) with only
get_liveness/get_mask_detector overridden, so it isolates the branch logic
being tested here, not the underlying models -- those have their own tests
in test_liveness.py and test_mask.py.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_liveness, get_mask_detector
from app.api.main import app
from app.liveness.base import LivenessResult
from app.mask.base import MaskResult

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_images"


def _identity_dirs() -> list[Path]:
    if not SAMPLE_DIR.exists():
        return []
    return [p for p in sorted(SAMPLE_DIR.iterdir()) if p.is_dir() and len(list(p.glob("*"))) >= 1]


pytestmark = pytest.mark.skipif(not _identity_dirs(), reason="needs sample_images/<name>/*.jpg")


class _FixedLiveness:
    def __init__(self, is_live: bool) -> None:
        self._is_live = is_live

    def check(self, image_bgr, bbox):  # type: ignore[no-untyped-def]
        return LivenessResult(is_live=self._is_live, score=0.95)


class _FixedMask:
    def __init__(self, has_mask: bool) -> None:
        self._has_mask = has_mask

    def check(self, image_bgr, bbox):  # type: ignore[no-untyped-def]
        return MaskResult(has_mask=self._has_mask, score=0.95)


def _probe_with_fixed_gates(
    client: TestClient, *, liveness_ok: bool, mask_present: bool
) -> dict[str, object]:
    identity_dir = _identity_dirs()[0]
    files = [("files", (p.name, p.read_bytes(), "image/jpeg")) for p in sorted(identity_dir.glob("*"))]
    enroll_resp = client.post(
        "/enroll",
        params={"name": identity_dir.name},
        files=files,
        headers={"X-API-Key": "test-enroll-api-key"},  # matches conftest.py's ENROLL_API_KEY
    )
    assert enroll_resp.status_code in (200, 409)  # 409 if already enrolled by another test

    app.dependency_overrides[get_liveness] = lambda: _FixedLiveness(liveness_ok)
    app.dependency_overrides[get_mask_detector] = lambda: _FixedMask(mask_present)
    try:
        probe_path = sorted(identity_dir.glob("*"))[0]
        with probe_path.open("rb") as f:
            resp = client.post("/verify", files={"file": (probe_path.name, f, "image/jpeg")})
    finally:
        app.dependency_overrides.pop(get_liveness, None)
        app.dependency_overrides.pop(get_mask_detector, None)

    assert resp.status_code == 200
    return resp.json()  # type: ignore[no-any-return]


def test_verify_denies_on_failed_liveness_despite_genuine_match() -> None:
    with TestClient(app) as client:
        body = _probe_with_fixed_gates(client, liveness_ok=False, mask_present=False)

    assert body["decision"] == "denied"
    assert body["deny_reason"] == "liveness_failed"


def test_verify_denies_on_detected_mask_despite_genuine_match() -> None:
    with TestClient(app) as client:
        body = _probe_with_fixed_gates(client, liveness_ok=True, mask_present=True)

    assert body["decision"] == "denied"
    assert body["deny_reason"] == "mask_detected"


def test_verify_grants_when_live_unmasked_and_genuine_match() -> None:
    with TestClient(app) as client:
        body = _probe_with_fixed_gates(client, liveness_ok=True, mask_present=False)

    assert body["decision"] == "granted"
    assert body["deny_reason"] is None
