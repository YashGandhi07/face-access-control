"""SQLAlchemy models. Embeddings are stored encrypted (see app/db/crypto.py)
-- spec requires encryption at rest for stored embeddings and snapshot
images; this project doesn't store snapshot images yet (no pipeline module
to capture them from), so only the embedding side applies so far.
"""

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, LargeBinary, String, UniqueConstraint, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


# AccessLog.deny_reason values where a face WAS detected but the check
# itself failed -- the "security event" bucket per app/api/main.py's
# verify(). Distinct from a missing face (handled by the PIN fallback, not
# a denial at all, so it never produces one of these).
SECURITY_DENY_REASONS = ("liveness_failed", "mask_detected", "no_match", "score_below_threshold")


class Identity(Base):
    __tablename__ = "identities"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    # Optional free-form profile fields (address, ID numbers, etc.) provided
    # at enrollment time, encrypted the same way as the embedding -- this is
    # at least as sensitive, arguably more so. Null if none were provided.
    profile_encrypted: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    enrollments: Mapped[list["Enrollment"]] = relationship(back_populates="identity")


class Enrollment(Base):
    __tablename__ = "enrollments"

    id: Mapped[int] = mapped_column(primary_key=True)
    identity_id: Mapped[int] = mapped_column(ForeignKey("identities.id"), nullable=False)
    embedding_encrypted: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    identity: Mapped[Identity] = relationship(back_populates="enrollments")


class AccessLog(Base):
    __tablename__ = "access_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    matched_name: Mapped[str | None] = mapped_column(String, nullable=True)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    decision: Mapped[str] = mapped_column(String, nullable=False)  # "granted" | "denied"
    # Why `decision` was "denied", when it was -- "liveness_failed" |
    # "mask_detected" | "no_match" | "score_below_threshold" | None
    # (granted). See SECURITY_DENY_REASONS above and app/api/main.py's
    # verify() for the gating order.
    deny_reason: Mapped[str | None] = mapped_column(String, nullable=True)
    # Gates `decision` (see verify()) using the model's own is_live decision,
    # a conservative default -- catch rate on this camera unmeasured yet
    # (see app/liveness/minifasnet_detector.py / spoof_eval.py).
    is_live: Mapped[bool] = mapped_column(nullable=False)
    liveness_score: Mapped[float] = mapped_column(Float, nullable=False)
    # Also gates `decision` now, same reasoning as is_live -- has_mask
    # reflects a pretrained classifier validated on real unmasked photos
    # through this project's own pipeline, but never validated on a real
    # masked photo from this camera (see app/mask/onnx_mask_detector.py).
    has_mask: Mapped[bool] = mapped_column(nullable=False, default=False)
    mask_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AttendanceLog(Base):
    """One row per identity per calendar day -- first grant of the day marks
    attendance, later grants that same day are no-ops (see app/api/main.py).
    `name` is denormalized (same pattern as AccessLog.matched_name) so
    attendance records survive even if the identity is later deleted.
    """

    __tablename__ = "attendance_logs"
    __table_args__ = (UniqueConstraint("identity_id", "date", name="uq_attendance_identity_date"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    identity_id: Mapped[int] = mapped_column(ForeignKey("identities.id"), nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    date: Mapped[str] = mapped_column(String, nullable=False)  # ISO date, e.g. "2026-09-02"
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EvalRun(Base):
    """One run of app/eval/run_eval.py -- the full pipeline eval harness
    (spec step 7). Mirrors what's logged to MLflow so results are queryable
    from the DB too without needing the MLflow UI.
    """

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    mlflow_run_id: Mapped[str] = mapped_column(String, nullable=False)
    far: Mapped[float] = mapped_column(Float, nullable=False)
    frr: Mapped[float] = mapped_column(Float, nullable=False)
    eer_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    n_genuine_pairs: Mapped[int] = mapped_column(nullable=False)
    n_unenrolled_pairs: Mapped[int] = mapped_column(nullable=False)
    # FAR/FRR at Settings.match_threshold as it actually stood at eval time
    # -- separate from `far`/`frr` above, which are at the EER point (a
    # balanced-tradeoff reference value, not what's actually deployed). This
    # is what the live system's real accept/reject behavior maps to.
    deployed_threshold_far: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    deployed_threshold_frr: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
