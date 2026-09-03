"""Live camera pipeline: capture -> detect -> liveness -> align+embed ->
match -> decision, with a HUD (corner brackets + scan line) over every
detected face, rolling p50/p95 latency printed periodically, and every
decision logged to AccessLog (same as /verify).

When the recognized face is specifically `Settings.owner_identity_name`
(default "yash") -- not just any enrolled identity -- above
`Settings.sensitive_action_threshold` and flagged live, it then runs an
ACTIVE liveness challenge (app/pipeline/active_liveness.py: requires
observed head movement over a rolling 3s window, not just a static match -- a printed
photo held still can't produce this) before granting. Only once that
passes does it: show a welcome panel with the identity's decrypted profile
fields (see app/db/crypto.py), speak "Access granted" + a greeting aloud
(macOS `say`, see app/pipeline/greeting.py -- "Happy birthday" on their
stored birthday, otherwise "Welcome" + when they were last seen, from
AccessLog history), play a chime, and open `Settings.owner_folder_path` if
one is configured. All of this uses the stricter sensitive_action_threshold
+ is_live + active-movement requirements, NOT the general match_threshold
placeholder /verify uses -- revealing PII or opening a folder needs a
higher bar than logging a match attempt.

After granting, the session goes IDLE and stops running the pipeline
entirely (no detect, no liveness, no embed, no match -- near-zero CPU)
until the laptop actually sleeps and wakes again. It re-arms specifically
off the camera-reconnect event below (macOS suspends the camera on sleep,
so a successful reconnect only happens after a real sleep/wake cycle), NOT
off a timer and NOT off simply looking away from the camera for a few
seconds -- staying in frame the whole time does not re-trigger it, and
neither does a brief glance away. Only closing and reopening the laptop
does.

This is a manual, interactive demo/ops tool -- requires camera access
(macOS: System Settings > Privacy & Security > Camera must have this
terminal/app enabled) and a display for cv2.imshow, so it can't be run or
verified from an automated shell. Press 'q' in the window to quit.

Run: python -m app.pipeline.live_loop
"""

import statistics
import subprocess
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Literal, cast

import cv2
import numpy as np
import structlog
from numpy.typing import NDArray
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import (
    get_cipher,
    get_detector,
    get_embedder,
    get_engine,
    get_face_index,
    get_liveness,
    get_mask_detector,
)
from app.config import Settings, get_settings
from app.db.models import AccessLog
from app.pipeline.active_liveness import ActiveLivenessTracker
from app.pipeline.capture import open_capture
from app.pipeline.greeting import build_welcome_message
from app.pipeline.history import last_seen as get_last_seen
from app.pipeline.hud import (
    draw_challenge_hint,
    draw_idle_hud,
    draw_overlay,
    draw_scanning_hint,
    draw_welcome_panel,
)
from app.pipeline.index_loader import load_index_and_profiles
from app.pipeline.orchestrator import FacePipeline, FaceResult
from app.pipeline.policy import effective_decision, is_owner_recognized

logger = structlog.get_logger()

LATENCY_WINDOW = 100
PRINT_EVERY_N_FRAMES = 30
STALE_TRACKER_GAP_SECONDS = 2.0  # owner missing this long resets the active-liveness challenge
DENIED_SPEAK_COOLDOWN_SECONDS = 5.0  # re-announce for a still-present denied face, not every frame
STRANGER_SCAN_SECONDS = 1.5  # matches the owner's active-liveness duration -- same scan pacing for anyone

GRANT_SOUND = "/System/Library/Sounds/Glass.aiff"

CAMERA_RECONNECT_MAX_ATTEMPTS = 10
CAMERA_RECONNECT_DELAY_SECONDS = 3.0
CONSECUTIVE_FAILURE_THRESHOLD = 5  # ignore isolated dropped frames, only reconnect on a real run of failures

SessionState = Literal["active", "idle"]


def _speak(text: str) -> None:
    # macOS-only; fire-and-forget so it doesn't block the frame loop
    subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _play_sound(path: str) -> None:
    subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _open_owner_folder(path: str) -> None:
    subprocess.Popen(["open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _log_decisions(
    session_factory: sessionmaker[Session], faces: list[FaceResult], settings: Settings
) -> None:
    session = session_factory()
    try:
        for face in faces:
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


def _latency_summary(latency_windows: dict[str, deque[float]]) -> dict[str, dict[str, float]]:
    summary = {}
    for stage, values in latency_windows.items():
        if not values:
            continue
        sorted_values = sorted(values)
        p95_index = int(round(0.95 * (len(sorted_values) - 1)))
        summary[stage] = {
            "p50_ms": round(statistics.median(sorted_values), 1),
            "p95_ms": round(sorted_values[p95_index], 1),
        }
    return summary


def main() -> None:
    settings = get_settings()
    cipher = get_cipher()
    profiles = load_index_and_profiles(cipher)

    detector = get_detector()
    pipeline = FacePipeline(
        detector=detector,
        liveness=get_liveness(),
        mask=get_mask_detector(),
        embedder=get_embedder(),
        index=get_face_index(),
        match_threshold=settings.match_threshold,
    )

    cap = open_capture(settings.camera_source)
    session_factory = sessionmaker(bind=get_engine())
    latency_windows: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=LATENCY_WINDOW))
    frame_count = 0
    last_owner_seen_ts = 0.0
    last_denied_speak_ts = 0.0
    last_stranger_seen_ts = 0.0
    stranger_scan_start_ts = 0.0
    active_tracker = ActiveLivenessTracker()

    session_state: SessionState = "active"

    consecutive_read_failures = 0

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                # A single dropped frame happens occasionally for reasons
                # that have nothing to do with sleep (transient camera
                # contention, etc.) -- treating every one as "reconnect
                # now" was firing the reconnect cascade far too often, per
                # user report. Only a run of CONSECUTIVE failures is a
                # real signal of an actual sleep/disconnect, so just skip
                # a lone bad frame and keep going.
                consecutive_read_failures += 1
                if consecutive_read_failures < CONSECUTIVE_FAILURE_THRESHOLD:
                    continue

                # macOS suspends the camera device during sleep; reads keep
                # failing after waking until the device is reopened. Try to
                # recover by reopening it before giving up -- otherwise
                # every sleep/wake would silently end the whole process. A
                # successful reconnect here only happens after a real
                # sleep/wake cycle, which is also what re-arms an idled
                # session below -- see the module docstring.
                logger.warning(
                    "frame_read_failed",
                    consecutive_failures=consecutive_read_failures,
                    action="attempting_reconnect",
                )
                cap.release()
                reconnected = False
                for attempt in range(1, CAMERA_RECONNECT_MAX_ATTEMPTS + 1):
                    time.sleep(CAMERA_RECONNECT_DELAY_SECONDS)
                    try:
                        cap = open_capture(settings.camera_source)
                    except RuntimeError:
                        logger.warning("camera_reconnect_attempt_failed", attempt=attempt)
                        continue
                    reconnected = True
                    logger.info("camera_reconnected", attempt=attempt)
                    break
                consecutive_read_failures = 0
                if not reconnected:
                    logger.error("camera_reconnect_gave_up", attempts=CAMERA_RECONNECT_MAX_ATTEMPTS)
                    break
                if session_state == "idle":
                    session_state = "active"
                    active_tracker.reset()
                    logger.info("session_rearmed", reason="camera_reconnected")
                continue
            consecutive_read_failures = 0
            frame = cast(NDArray[np.uint8], raw_frame)

            if session_state == "idle":
                # No detect/liveness/embed/match at all while idle -- only
                # the camera-reconnect branch above re-arms this, not
                # anything that happens to this frame.
                draw_idle_hud(frame)
                cv2.imshow("Face Access Control (press q to quit)", frame)
                frame_count += 1
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            try:
                result = pipeline.process_frame(frame)
            except ValueError:
                # A degenerate 5-point landmark set (glancing angle, motion
                # blur, partial occlusion) can make align_face/embed raise
                # ValueError for this one detection -- this must not take
                # down the continuously-running access-control loop over a
                # single bad frame. Show the raw frame and move on; the next
                # frame typically has usable landmarks again.
                logger.warning("frame_processing_failed", frame=frame_count, exc_info=True)
                cv2.imshow("Face Access Control (press q to quit)", frame)
                frame_count += 1
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            for stage, ms in result.stage_latencies_ms.items():
                latency_windows[stage].append(ms)

            now = time.monotonic()
            denied_now = [f for f in result.faces if not is_owner_recognized(f, settings)]
            if denied_now:
                if now - last_stranger_seen_ts > STALE_TRACKER_GAP_SECONDS:
                    stranger_scan_start_ts = now  # new appearance -- restart the scan window
                last_stranger_seen_ts = now
            stranger_scan_elapsed = now - stranger_scan_start_ts
            # Anyone not owner-recognized gets the same visible "fully
            # scanning" moment the owner gets from the active-liveness ring
            # below, instead of instantly flashing red the first frame
            # they're seen -- checked against a real unenrolled person, not
            # just a still photo, per user report that denial felt instant.
            stranger_still_scanning = bool(denied_now) and stranger_scan_elapsed < STRANGER_SCAN_SECONDS

            settled_faces = [
                f for f in result.faces if is_owner_recognized(f, settings) or not stranger_still_scanning
            ]
            draw_overlay(frame, settled_faces, now, settings)
            if stranger_still_scanning:
                progress = min(1.0, stranger_scan_elapsed / STRANGER_SCAN_SECONDS)
                for face in denied_now:
                    draw_scanning_hint(frame, face, progress)

            for face in result.faces:
                if not is_owner_recognized(face, settings):
                    if stranger_still_scanning:
                        continue  # still in the scan window -- not a final decision yet
                    # One announcement per still-present denied face, not
                    # once per frame (30fps would spawn dozens of `say`
                    # processes back to back) -- same cooldown pattern as
                    # active_tracker's stale-gap reset below.
                    if now - last_denied_speak_ts > DENIED_SPEAK_COOLDOWN_SECONDS:
                        _speak("Access denied. Not in system.")
                        last_denied_speak_ts = now
                    continue

                now = time.monotonic()
                if now - last_owner_seen_ts > STALE_TRACKER_GAP_SECONDS:
                    active_tracker.reset()
                last_owner_seen_ts = now
                active_tracker.update(face.landmarks, now)

                if not active_tracker.has_moved_enough():
                    draw_challenge_hint(frame, face, active_tracker.progress())
                    continue

                profile = profiles.get(face.matched_name or "", {})
                # Query BEFORE logging this frame's AccessLog row below, so
                # "last seen" reflects a genuinely prior visit, not this one.
                last_seen_at = get_last_seen(session_factory, face.matched_name or "")
                greeting = build_welcome_message(
                    face.matched_name or "", profile, last_seen_at, datetime.now()
                )
                message = f"Access granted. {greeting}"
                draw_welcome_panel(frame, face, profile, message, settings, len(settled_faces))

                active_tracker.reset()  # require a fresh challenge next time
                _play_sound(GRANT_SOUND)
                _speak(message)
                if settings.owner_folder_path:
                    _open_owner_folder(settings.owner_folder_path)
                    logger.info("owner_folder_opened", path=settings.owner_folder_path)

                session_state = "idle"
                logger.info("session_idled")
                break  # one grant per active session, even with multiple faces in frame

            if result.faces:
                _log_decisions(session_factory, result.faces, settings)

            cv2.imshow("Face Access Control (press q to quit)", frame)

            frame_count += 1
            if frame_count % PRINT_EVERY_N_FRAMES == 0:
                logger.info("latency_summary", frame=frame_count, **_latency_summary(latency_windows))

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
