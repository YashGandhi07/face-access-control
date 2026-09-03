"""Access-history lookups shared by live_loop.py and unlock_documents.py."""

from datetime import datetime

from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AccessLog


def last_seen(session_factory: sessionmaker[Session], name: str) -> datetime | None:
    session = session_factory()
    try:
        log = (
            session.query(AccessLog)
            .filter_by(matched_name=name, decision="granted")
            .order_by(AccessLog.created_at.desc())
            .first()
        )
        return log.created_at if log else None
    finally:
        session.close()
