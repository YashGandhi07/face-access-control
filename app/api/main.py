"""FastAPI app: /health, /enroll, /verify, /identities, /logs, /eval,
/attendance.

/enroll requires an `X-API-Key` header matching Settings.enroll_api_key --
without it, anyone with network access to this API could register
themselves as a trusted identity (see app.api.deps.require_enroll_api_key).
/identities, /logs and /attendance need the same key: they list names and
access history.

/eval is read-only here -- it returns past runs of `python -m
app.eval.run_eval` (see that module), not a trigger to run a new one
synchronously over HTTP (model loading + inference makes that too slow for
a request/response cycle).

/verify gates on liveness, mask, and an actual identity match BEFORE
granting -- a failed liveness check, a detected mask, no match, or a
too-low score all deny access outright (see the comment in `verify()` for
the exact order and `deny_reason` values). The liveness/mask gates use the
models' own is_live/has_mask decisions as a conservative default rather
than a threshold empirically tuned against real presentation attacks on
this camera. The tradeoff accepted for now is more false rejections in
exchange for never silently granting a known-suspicious case. Every denial
where a face WAS detected is logged as a security event (see
app.db.models.SECURITY_DENY_REASONS) -- no fallback is offered for any of
them.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter
from typing import Annotated, cast

import cv2
import numpy as np
import structlog
from fastapi import Depends, FastAPI, HTTPException, Query, Request, UploadFile
from numpy.typing import NDArray
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session

from app.api.deps import (
    get_cipher,
    get_db,
    get_detector,
    get_embedder,
    get_engine,
    get_face_index,
    get_liveness,
    get_mask_detector,
    require_enroll_api_key,
)
from app.config import get_settings
from app.db.crypto import EmbeddingCipher
from app.db.models import SECURITY_DENY_REASONS, AccessLog, AttendanceLog, Enrollment, EvalRun, Identity
from app.db.session import init_db
from app.detection.base import Detector
from app.embedding.base import Embedder
from app.embedding.enrollment import enroll_multi_shot
from app.liveness.base import LivenessDetector
from app.mask.base import MaskDetector
from app.matching.faiss_index import FaceIndex

logger = structlog.get_logger()

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = get_engine()
    init_db(engine)

    # Rebuild the FAISS index from whatever's already enrolled in the DB --
    # the index is in-memory only, the DB is the source of truth.
    from sqlalchemy.orm import sessionmaker

    session = sessionmaker(bind=engine)()
    try:
        cipher = get_cipher()
        index = get_face_index()
        # get_face_index() is a process-lifetime singleton and lifespan can
        # run more than once in the same process (e.g. multiple TestClient
        # context entries in tests), so clear before repopulating or
        # vectors accumulate duplicates across restarts.
        index.clear()
        for identity in session.query(Identity).all():
            for enrollment in identity.enrollments:
                embedding = cipher.decrypt(enrollment.embedding_encrypted)
                index.add(identity.name, embedding)
        logger.info("face_index_loaded", n_identities=len(index))
    finally:
        session.close()

    yield


app = FastAPI(title="Face Access Control", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]


def _decode_image(raw: bytes) -> NDArray[np.uint8]:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if raw else None  # OpenCV raises on an empty buffer
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode image")
    return cast(NDArray[np.uint8], img)


@app.get("/health")
def health() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "env": settings.env}


@app.post("/enroll", dependencies=[Depends(require_enroll_api_key)])
async def enroll(
    name: str,
    files: list[UploadFile],
    db: Annotated[Session, Depends(get_db)],
    detector: Annotated[Detector, Depends(get_detector)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    cipher: Annotated[EmbeddingCipher, Depends(get_cipher)],
    index: Annotated[FaceIndex, Depends(get_face_index)],
    profile_json: str | None = None,
    update: bool = False,
) -> dict[str, object]:
    """Enrolls a new identity, or -- if `update=true` -- adds another
    enrollment batch to an existing one instead of 409ing. `Identity` /
    `Enrollment` are already one-to-many (see app/db/models.py) and the
    FAISS index already supports multiple vectors per name (the startup
    lifespan loop adds one per Enrollment row), so an update just adds a
    new row/vector rather than replacing anything -- re-verifying against
    an older enrollment batch still works. `update=false` (the default)
    keeps the original create-once behavior unchanged.
    """
    existing = db.query(Identity).filter_by(name=name).first()
    if existing is not None and not update:
        raise HTTPException(
            status_code=409,
            detail=f"identity '{name}' already enrolled (pass update=true to add another enrollment batch)",
        )

    profile: dict[str, object] | None = None
    if profile_json is not None:
        try:
            profile = json.loads(profile_json)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"profile_json is not valid JSON: {e}") from e
        if not isinstance(profile, dict):
            raise HTTPException(status_code=400, detail="profile_json must be a JSON object")

    embeddings = []
    for f in files:
        img = _decode_image(await f.read())
        detections = detector.detect(img)
        if len(detections) != 1:
            continue  # with several faces in view there is no telling whose name this is
        try:
            embeddings.append(embedder.embed(img, detections[0].landmarks))
        except ValueError:  # landmarks too distorted to align
            continue

    if not embeddings:
        raise HTTPException(status_code=400, detail="no provided image shows exactly one usable face")

    enrolled_vector = enroll_multi_shot(embeddings)

    if existing is not None:
        identity = existing
        if profile is not None:
            identity.profile_encrypted = cipher.encrypt_json(profile)
    else:
        identity = Identity(
            name=name, profile_encrypted=cipher.encrypt_json(profile) if profile is not None else None
        )
        db.add(identity)
        db.flush()

    db.add(Enrollment(identity_id=identity.id, embedding_encrypted=cipher.encrypt(enrolled_vector)))
    db.commit()

    index.add(name, enrolled_vector)

    logger.info(
        "identity_enrolled" if existing is None else "identity_enrollment_updated",
        name=name,
        n_images_used=len(embeddings),
        n_images_provided=len(files),
        has_profile=profile is not None,
    )
    return {
        "identity": name,
        "images_used": len(embeddings),
        "images_provided": len(files),
        "updated": existing is not None,
    }


def _mark_attendance(db: Session, identity: Identity, seen_at: datetime) -> None:
    """Records the first grant of the day for this identity. A second grant
    the same day is a no-op -- this is a presence log, not a visit counter.
    Not race-safe under concurrent requests for the same identity+day (the
    check-then-insert isn't atomic); acceptable here since this is a single
    local API, not a multi-instance deployment.
    """
    today = seen_at.astimezone().date().isoformat()  # the day where the door is, not the UTC day
    already_marked = (
        db.query(AttendanceLog).filter_by(identity_id=identity.id, date=today).first() is not None
    )
    if already_marked:
        return
    db.add(AttendanceLog(identity_id=identity.id, name=identity.name, date=today, first_seen_at=seen_at))
    db.commit()


@app.post("/verify")
@limiter.limit(get_settings().verify_rate_limit)
async def verify(
    request: Request,
    file: UploadFile,
    db: Annotated[Session, Depends(get_db)],
    detector: Annotated[Detector, Depends(get_detector)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    index: Annotated[FaceIndex, Depends(get_face_index)],
    liveness: Annotated[LivenessDetector, Depends(get_liveness)],
    mask_detector: Annotated[MaskDetector, Depends(get_mask_detector)],
) -> dict[str, object]:
    settings = get_settings()
    start = perf_counter()

    img = _decode_image(await file.read())
    detections = detector.detect(img)
    if not detections:
        # NOT a security event and NOT logged to AccessLog -- no face at all
        # is an environmental problem (camera/lighting), not a suspicious
        # attempt.
        raise HTTPException(status_code=400, detail="no face detected")

    liveness_result = liveness.check(img, detections[0].bbox)
    mask_result = mask_detector.check(img, detections[0].bbox)

    try:
        embedding = embedder.embed(img, detections[0].landmarks)
    except ValueError as e:  # landmarks too distorted to align: a bad frame, like no face at all
        raise HTTPException(status_code=400, detail="face not clear enough to compare") from e
    matches = index.search(embedding, k=1)

    matched_name = matches[0][0] if matches else None
    score = matches[0][1] if matches else -2.0

    # Gating order: liveness and mask are checked FIRST and short-circuit the
    # match score entirely -- a live-check-failed or masked face is rejected
    # regardless of how well it scores against an enrolled identity. Both
    # gates use conservative, not-yet-empirically-tuned defaults (the
    # model's own is_live/has_mask decision, not a separately swept
    # threshold) because neither model's catch rate on real presentation
    # attacks against this camera has been measured (see
    # app/mask/onnx_mask_detector.py). Accepted tradeoff: more false
    # rejections now in exchange for not silently granting a
    # known-suspicious case, which is worse for an access-control system.
    # `no_match` (matched_name is None, e.g. an empty index) is its own
    # reason, separate from "matched someone but too weakly" -- both
    # denied, but conflating them would hide whether the index is even
    # populated.
    deny_reason: str | None = None
    if not liveness_result.is_live:
        decision = "denied"
        deny_reason = "liveness_failed"
    elif mask_result.has_mask:
        decision = "denied"
        deny_reason = "mask_detected"
    elif matched_name is None:
        decision = "denied"
        deny_reason = "no_match"
    else:
        decision = "granted" if score >= settings.match_threshold else "denied"
        deny_reason = None if decision == "granted" else "score_below_threshold"

    db.add(
        AccessLog(
            matched_name=matched_name,
            score=score,
            decision=decision,
            deny_reason=deny_reason,
            is_live=liveness_result.is_live,
            liveness_score=liveness_result.score,
            has_mask=mask_result.has_mask,
            mask_score=mask_result.score,
        )
    )
    db.commit()

    if decision == "granted":
        # matched_name is guaranteed non-None here (the no_match branch
        # above already denied that case).
        assert matched_name is not None
        identity = db.query(Identity).filter_by(name=matched_name).first()
        if identity is not None:
            _mark_attendance(db, identity, datetime.now(timezone.utc))
    elif deny_reason in SECURITY_DENY_REASONS:
        logger.warning(
            "security_event",
            deny_reason=deny_reason,
            matched_name=matched_name,
            score=score,
        )

    latency_ms = (perf_counter() - start) * 1000
    logger.info(
        "verify_decision",
        matched_name=matched_name,
        score=score,
        decision=decision,
        deny_reason=deny_reason,
        is_live=liveness_result.is_live,
        liveness_score=liveness_result.score,
        has_mask=mask_result.has_mask,
        mask_score=mask_result.score,
        latency_ms=round(latency_ms, 2),
    )
    return {
        "matched_name": matched_name,
        "score": score,
        "decision": decision,
        "deny_reason": deny_reason,
        "is_live": liveness_result.is_live,
        "liveness_score": liveness_result.score,
        "has_mask": mask_result.has_mask,
        "mask_score": mask_result.score,
    }


@app.get("/identities", dependencies=[Depends(require_enroll_api_key)])
def list_identities(db: Annotated[Session, Depends(get_db)]) -> list[dict[str, object]]:
    return [
        {"name": identity.name, "created_at": _isoformat(identity.created_at)}
        for identity in db.query(Identity).all()
    ]


@app.get("/logs", dependencies=[Depends(require_enroll_api_key)])
def list_logs(
    db: Annotated[Session, Depends(get_db)], limit: Annotated[int, Query(ge=1, le=500)] = 50
) -> list[dict[str, object]]:
    logs = db.query(AccessLog).order_by(AccessLog.id.desc()).limit(limit).all()
    return [
        {
            "matched_name": log.matched_name,
            "score": log.score,
            "decision": log.decision,
            "deny_reason": log.deny_reason,
            "is_live": log.is_live,
            "liveness_score": log.liveness_score,
            "has_mask": log.has_mask,
            "mask_score": log.mask_score,
            "created_at": _isoformat(log.created_at),
        }
        for log in logs
    ]


@app.get("/eval")
def list_eval_runs(
    db: Annotated[Session, Depends(get_db)], limit: Annotated[int, Query(ge=1, le=500)] = 20
) -> list[dict[str, object]]:
    runs = db.query(EvalRun).order_by(EvalRun.id.desc()).limit(limit).all()
    return [
        {
            "mlflow_run_id": run.mlflow_run_id,
            "far": run.far,
            "frr": run.frr,
            "eer_threshold": run.eer_threshold,
            "n_genuine_pairs": run.n_genuine_pairs,
            "n_unenrolled_pairs": run.n_unenrolled_pairs,
            "created_at": _isoformat(run.created_at),
        }
        for run in runs
    ]


@app.get("/attendance", dependencies=[Depends(require_enroll_api_key)])
def attendance(db: Annotated[Session, Depends(get_db)], date: str | None = None) -> dict[str, object]:
    target_date = date or datetime.now().astimezone().date().isoformat()
    present = (
        db.query(AttendanceLog)
        .filter_by(date=target_date)
        .order_by(AttendanceLog.first_seen_at)
        .all()
    )
    present_names = {row.name for row in present}
    absent_names = [
        identity.name for identity in db.query(Identity).all() if identity.name not in present_names
    ]
    return {
        "date": target_date,
        "present": [
            {"name": row.name, "first_seen_at": _isoformat(row.first_seen_at)} for row in present
        ],
        "absent": absent_names,
    }


def _isoformat(dt: datetime) -> str:
    return dt.isoformat()
