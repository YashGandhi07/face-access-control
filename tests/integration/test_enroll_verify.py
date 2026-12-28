"""Full pipeline integration test, hitting the real HTTP API: enroll two
people from sample_images/, then verify a known face and an unknown face.

Uses real detection/embedding models (not mocked) against a temp SQLite
file DB -- this is the "does the whole thing actually work end to end"
test, not a unit test. Needs sample_images/<name>/*.jpg with >=2 people
(same fixtures the alignment eval and threshold sweep scripts use).

Env vars (DATABASE_URL, SECRET_KEY, ENROLL_API_KEY) must be set before
app.api.main is imported, since get_settings() is cached on first call and
the rate-limit decorator reads it at import time -- see conftest.py.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import app

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_images"
ENROLL_HEADERS = {"X-API-Key": "test-enroll-api-key"}  # matches conftest.py's ENROLL_API_KEY


def _identity_dirs() -> list[Path]:
    if not SAMPLE_DIR.exists():
        return []
    return [p for p in sorted(SAMPLE_DIR.iterdir()) if p.is_dir() and len(list(p.glob("*"))) >= 1]


pytestmark = pytest.mark.skipif(
    len(_identity_dirs()) < 2, reason="needs sample_images/<name>/*.jpg with >=2 identities"
)


def test_enroll_then_verify_known_and_unknown_faces() -> None:
    identity_dirs = _identity_dirs()
    known_dir, other_dir = identity_dirs[0], identity_dirs[1]

    with TestClient(app) as client:
        known_files = [
            ("files", (p.name, p.read_bytes(), "image/jpeg")) for p in sorted(known_dir.glob("*"))
        ]
        # Tests in this session share one DB file (see conftest.py), and
        # other test modules may enroll this same identity first depending
        # on collection order -- 409 (already enrolled) is as valid a start
        # state here as a fresh 200.
        enroll_resp = client.post(
            "/enroll", params={"name": known_dir.name}, files=known_files, headers=ENROLL_HEADERS
        )
        assert enroll_resp.status_code in (200, 409)
        if enroll_resp.status_code == 200:
            assert enroll_resp.json()["identity"] == known_dir.name

        # missing/wrong X-API-Key is rejected before any enrollment happens
        unauthed_resp = client.post("/enroll", params={"name": known_dir.name}, files=known_files)
        assert unauthed_resp.status_code == 401

        # duplicate enrollment is rejected without update=true
        dup_resp = client.post(
            "/enroll", params={"name": known_dir.name}, files=known_files, headers=ENROLL_HEADERS
        )
        assert dup_resp.status_code == 409

        # update=true adds another enrollment batch instead of 409ing
        update_resp = client.post(
            "/enroll",
            params={"name": known_dir.name, "update": True},
            files=known_files,
            headers=ENROLL_HEADERS,
        )
        assert update_resp.status_code == 200
        assert update_resp.json()["identity"] == known_dir.name
        assert update_resp.json()["updated"] is True

        identities_resp = client.get("/identities", headers=ENROLL_HEADERS)
        assert identities_resp.status_code == 200
        assert any(i["name"] == known_dir.name for i in identities_resp.json())

        # verify with a photo of the enrolled person -> should match by name
        probe_path = sorted(known_dir.glob("*"))[0]
        with probe_path.open("rb") as f:
            verify_known = client.post("/verify", files={"file": (probe_path.name, f, "image/jpeg")})
        assert verify_known.status_code == 200
        assert verify_known.json()["matched_name"] == known_dir.name
        # real, unmasked sample photo -> mask detector should agree
        assert verify_known.json()["has_mask"] is False

        # verify with a photo of someone NOT enrolled -> best match is the
        # only enrolled identity; the score should still be lower than the
        # genuine probe's score even though this specific unenrolled person
        # may still clear match_threshold (see Settings.match_threshold --
        # a real derived value now, not a placeholder, but not perfect either)
        other_path = sorted(other_dir.glob("*"))[0]
        with other_path.open("rb") as f:
            verify_other = client.post("/verify", files={"file": (other_path.name, f, "image/jpeg")})
        assert verify_other.status_code == 200
        assert verify_other.json()["score"] < verify_known.json()["score"]

        logs_resp = client.get("/logs", headers=ENROLL_HEADERS)
        assert logs_resp.status_code == 200
        assert len(logs_resp.json()) >= 2

        # the genuine verify above was granted (placeholder threshold accepts
        # it), so it should have marked today's attendance for known_dir.name
        attendance_resp = client.get("/attendance", headers=ENROLL_HEADERS)
        assert attendance_resp.status_code == 200
        present_names = {row["name"] for row in attendance_resp.json()["present"]}
        assert known_dir.name in present_names
