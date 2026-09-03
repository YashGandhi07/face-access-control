"""Single-shot face check gating access to the real ~/Documents folder.
Meant to be double-clicked via a small launcher app (see
scripts/build_launchers.sh), not run continuously like live_loop.py.

Locking/unlocking is done via chmod on ~/Documents itself -- NOT the
project's own home, which was deliberately relocated outside Documents
(see README) precisely so this script and its dependencies (the venv, the
DB connection, the enrolled-identity index) are never themselves locked
away by the folder they're gating.

Uses the same stricter sensitive_action_threshold + is_live requirement as
live_loop.py's owner-only actions -- see app/pipeline/policy.py.

Run: python -m app.pipeline.unlock_documents
"""

import subprocess
from datetime import datetime
from pathlib import Path
from typing import cast

import numpy as np
import structlog
from numpy.typing import NDArray
from sqlalchemy.orm import sessionmaker

from app.api.deps import (
    get_cipher,
    get_detector,
    get_embedder,
    get_engine,
    get_face_index,
    get_liveness,
    get_mask_detector,
)
from app.config import get_settings
from app.db.models import AccessLog
from app.pipeline.capture import open_capture
from app.pipeline.greeting import build_welcome_message
from app.pipeline.history import last_seen as get_last_seen
from app.pipeline.index_loader import load_index_and_profiles
from app.pipeline.orchestrator import FacePipeline
from app.pipeline.policy import is_owner_recognized

logger = structlog.get_logger()

DOCUMENTS_PATH = Path.home() / "Documents"
UNLOCKED_MODE = 0o755
N_WARMUP_FRAMES = 5  # let auto-exposure/focus settle before the frame we actually use


def _alert(title: str, message: str) -> None:
    script = f'display alert "{title}" message "{message}" as critical'
    subprocess.run(["osascript", "-e", script], check=False)


def _speak(text: str) -> None:
    subprocess.run(["say", text], check=False)


def main() -> None:
    settings = get_settings()
    cipher = get_cipher()
    profiles = load_index_and_profiles(cipher)

    pipeline = FacePipeline(
        detector=get_detector(),
        liveness=get_liveness(),
        mask=get_mask_detector(),
        embedder=get_embedder(),
        index=get_face_index(),
        match_threshold=settings.match_threshold,
    )

    cap = open_capture(settings.camera_source)
    try:
        frame: NDArray[np.uint8] | None = None
        for _ in range(N_WARMUP_FRAMES):
            ret, raw = cap.read()
            if ret:
                frame = cast(NDArray[np.uint8], raw)
    finally:
        cap.release()

    if frame is None:
        logger.warning("documents_unlock_no_frame")
        _alert("Camera Error", "Could not capture a frame from the camera.")
        return

    result = pipeline.process_frame(frame)

    if not result.faces:
        logger.info("documents_unlock_denied", reason="no_face_detected")
        _alert("NOT AUTHORIZED", "No face detected.")
        _speak("Not authorized")
        return

    # Multiple faces can appear in one frame (owner + a bystander); grant if
    # the owner is recognized in ANY of them, not just whichever the
    # detector happened to return first -- detector output isn't guaranteed
    # to be owner-first. Prefer an owner-recognized face if one exists,
    # otherwise fall back to the top detection for logging/messaging.
    face = next((f for f in result.faces if is_owner_recognized(f, settings)), result.faces[0])
    authorized = is_owner_recognized(face, settings)

    session_factory = sessionmaker(bind=get_engine())
    session = session_factory()
    try:
        session.add(
            AccessLog(
                matched_name=face.matched_name,
                score=face.score,
                decision="granted" if authorized else "denied",
                is_live=face.is_live,
                liveness_score=face.liveness_score,
            )
        )
        session.commit()
    finally:
        session.close()

    if not authorized:
        logger.info(
            "documents_unlock_denied",
            matched_name=face.matched_name,
            score=face.score,
            is_live=face.is_live,
        )
        _alert("NOT AUTHORIZED", "Face not recognized.")
        _speak("Not authorized")
        return

    DOCUMENTS_PATH.chmod(UNLOCKED_MODE)
    subprocess.run(["open", str(DOCUMENTS_PATH)], check=False)

    last_seen_at = get_last_seen(session_factory, face.matched_name or "")
    profile = profiles.get(face.matched_name or "", {})
    message = build_welcome_message(face.matched_name or "", profile, last_seen_at, datetime.now())
    _speak(message)
    logger.info("documents_unlocked", matched_name=face.matched_name, score=face.score)


if __name__ == "__main__":
    main()
