"""Single-shot owner welcome check: opens the camera, shows a window with
the same HUD as live_loop.py (corner brackets, scan line, verification
progress bar, welcome panel) for up to MAX_CAPTURE_SECONDS, and if the
owner is recognized + passes the active liveness challenge within that
window, grants once (speech, chime, opens Settings.owner_folder_path).
The window closes automatically shortly after -- no continuous scanning
loop, meant to be triggered once per real wake/login event by
wake_watcher.py, not run continuously itself.

Every frame's decision is still logged to AccessLog via
app/pipeline/policy.py's effective_decision, same as live_loop.py.

Run directly for a one-off manual check: python -m app.pipeline.welcome_once
"""

import subprocess
import time
from datetime import datetime
from typing import cast

import cv2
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
from app.pipeline.active_liveness import ActiveLivenessTracker
from app.pipeline.capture import open_capture
from app.pipeline.greeting import build_welcome_message
from app.pipeline.history import last_seen as get_last_seen
from app.pipeline.hud import draw_challenge_hint, draw_overlay, draw_welcome_panel
from app.pipeline.index_loader import load_index_and_profiles
from app.pipeline.orchestrator import FacePipeline
from app.pipeline.policy import effective_decision, is_owner_recognized

logger = structlog.get_logger()

MAX_CAPTURE_SECONDS = 10.0  # long enough to comfortably fit the 3s active-liveness movement window
POST_GRANT_DISPLAY_SECONDS = 2.5
GRANT_SOUND = "/System/Library/Sounds/Glass.aiff"
WINDOW_NAME = "Face Access Control"


def _speak(text: str) -> None:
    subprocess.run(["say", text], check=False)


def _play_sound(path: str) -> None:
    subprocess.run(["afplay", path], check=False)


def _open_owner_folder(path: str) -> None:
    subprocess.run(["open", path], check=False)


def run_welcome_check() -> bool:
    """Returns True if the owner was recognized and welcomed, False otherwise."""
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
    session_factory = sessionmaker(bind=get_engine())
    active_tracker = ActiveLivenessTracker()

    cap = open_capture(settings.camera_source)
    granted = False
    start = time.monotonic()
    try:
        while time.monotonic() - start < MAX_CAPTURE_SECONDS:
            ret, raw_frame = cap.read()
            if not ret:
                continue
            frame = cast(NDArray[np.uint8], raw_frame)

            try:
                result = pipeline.process_frame(frame)
            except ValueError:  # landmarks too distorted to align; the next frame is usually fine
                continue
            draw_overlay(frame, result.faces, time.monotonic(), settings)

            if result.faces:
                session = session_factory()
                try:
                    for face in result.faces:
                        session.add(
                            AccessLog(
                                matched_name=face.matched_name,
                                score=face.score,
                                decision=effective_decision(face, settings),
                                is_live=face.is_live,
                                liveness_score=face.liveness_score,
                            )
                        )
                    session.commit()
                finally:
                    session.close()

            for face in result.faces:
                if not is_owner_recognized(face, settings):
                    continue
                active_tracker.update(face.landmarks, time.monotonic())
                if not active_tracker.has_moved_enough():
                    draw_challenge_hint(frame, face, active_tracker.progress())
                    continue

                profile = profiles.get(face.matched_name or "", {})
                last_seen_at = get_last_seen(session_factory, face.matched_name or "")
                greeting = build_welcome_message(
                    face.matched_name or "", profile, last_seen_at, datetime.now()
                )
                message = f"Access granted. {greeting}"
                draw_welcome_panel(frame, face, profile, message, settings, len(result.faces))
                cv2.imshow(WINDOW_NAME, frame)
                cv2.waitKey(1)

                _play_sound(GRANT_SOUND)
                _speak(message)
                if settings.owner_folder_path:
                    _open_owner_folder(settings.owner_folder_path)
                logger.info("welcome_granted", matched_name=face.matched_name, score=face.score)
                granted = True
                break

            cv2.imshow(WINDOW_NAME, frame)
            cv2.waitKey(1)
            if granted:
                break

        if granted:
            # keep the granted frame up briefly so it's actually visible,
            # not just flashed for one frame
            end = time.monotonic() + POST_GRANT_DISPLAY_SECONDS
            while time.monotonic() < end:
                cv2.waitKey(50)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # macOS needs a pump after destroyAllWindows to actually close the window

    if not granted:
        logger.info("welcome_check_no_grant", duration_s=round(time.monotonic() - start, 1))
    return granted


if __name__ == "__main__":
    run_welcome_check()
