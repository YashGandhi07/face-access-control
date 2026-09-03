"""Rebuilds the in-memory FAISS index (and a name->profile cache) from the
DB -- shared by every entrypoint that needs to recognize enrolled
identities (live_loop, unlock_documents), since the index itself is
in-memory only and the DB is the source of truth.
"""

from typing import Any

import structlog
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_engine, get_face_index
from app.db.crypto import EmbeddingCipher
from app.db.models import Identity

logger = structlog.get_logger()


def load_index_and_profiles(cipher: EmbeddingCipher) -> dict[str, dict[str, Any]]:
    engine = get_engine()
    session = sessionmaker(bind=engine)()
    profiles: dict[str, dict[str, Any]] = {}
    try:
        index = get_face_index()
        # get_face_index() is a process-lifetime singleton; this function is
        # called on every wake event by wake_watcher.py, so it must clear
        # the index before repopulating it or vectors accumulate duplicates
        # forever across sleep/wake cycles.
        index.clear()
        for identity in session.query(Identity).all():
            for enrollment in identity.enrollments:
                embedding = cipher.decrypt(enrollment.embedding_encrypted)
                index.add(identity.name, embedding)
            if identity.profile_encrypted is not None:
                profiles[identity.name] = cipher.decrypt_json(identity.profile_encrypted)
        logger.info("face_index_loaded", n_identities=len(index), n_profiles=len(profiles))
    finally:
        session.close()
    return profiles
