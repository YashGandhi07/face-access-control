from datetime import datetime, timezone

import pytest
from sqlalchemy.orm import Session

from app.db.models import AccessLog, AttendanceLog, Enrollment, Identity
from app.db.session import init_db, make_engine, make_session_factory


@pytest.fixture
def session() -> Session:
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    factory = make_session_factory(engine)
    return factory()


def test_identity_with_enrollment_round_trips(session: Session) -> None:
    identity = Identity(name="alice")
    session.add(identity)
    session.flush()

    enrollment = Enrollment(identity_id=identity.id, embedding_encrypted=b"ciphertext")
    session.add(enrollment)
    session.commit()

    fetched = session.query(Identity).filter_by(name="alice").one()
    assert len(fetched.enrollments) == 1
    assert fetched.enrollments[0].embedding_encrypted == b"ciphertext"


def test_identity_name_must_be_unique(session: Session) -> None:
    from sqlalchemy.exc import IntegrityError

    session.add(Identity(name="alice"))
    session.commit()
    session.add(Identity(name="alice"))

    with pytest.raises(IntegrityError):
        session.commit()


def test_access_log_records_decision(session: Session) -> None:
    session.add(
        AccessLog(matched_name="alice", score=0.9, decision="granted", is_live=True, liveness_score=0.99)
    )
    session.add(
        AccessLog(matched_name=None, score=0.1, decision="denied", is_live=False, liveness_score=0.2)
    )
    session.commit()

    logs = session.query(AccessLog).order_by(AccessLog.id).all()
    assert [log.decision for log in logs] == ["granted", "denied"]


def test_attendance_log_round_trips(session: Session) -> None:
    identity = Identity(name="alice")
    session.add(identity)
    session.flush()

    seen_at = datetime.now(timezone.utc)
    session.add(
        AttendanceLog(identity_id=identity.id, name="alice", date="2026-09-02", first_seen_at=seen_at)
    )
    session.commit()

    row = session.query(AttendanceLog).filter_by(name="alice").one()
    assert row.date == "2026-09-02"
    assert row.identity_id == identity.id


def test_attendance_log_one_per_identity_per_day(session: Session) -> None:
    from sqlalchemy.exc import IntegrityError

    identity = Identity(name="alice")
    session.add(identity)
    session.flush()

    session.add(
        AttendanceLog(
            identity_id=identity.id, name="alice", date="2026-09-02", first_seen_at=datetime.now(timezone.utc)
        )
    )
    session.commit()

    session.add(
        AttendanceLog(
            identity_id=identity.id, name="alice", date="2026-09-02", first_seen_at=datetime.now(timezone.utc)
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
