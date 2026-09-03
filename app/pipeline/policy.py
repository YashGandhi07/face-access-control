"""Decision policy for gating sensitive local actions (revealing profile
PII, opening/unlocking a folder) -- shared by live_loop.py and
unlock_documents.py. Deliberately stricter than the general
match_threshold /verify uses -- see app/config.py for why.
"""

from app.config import Settings
from app.pipeline.orchestrator import FaceResult


def is_owner_recognized(face: FaceResult, settings: Settings) -> bool:
    return (
        face.matched_name == settings.owner_identity_name
        and face.score >= settings.sensitive_action_threshold
        and face.is_live
        and not face.has_mask
    )


def effective_decision(face: FaceResult, settings: Settings) -> str:
    """"granted"/"denied" per the strict owner policy above -- NOT
    face.decision, which reflects the separate, unvalidated
    match_threshold placeholder and would otherwise show/log a stranger's
    face as "granted" just because match_threshold accepts almost
    anything. Anywhere this project displays or logs a decision tied to
    the owner-only actions (live_loop.py's HUD and AccessLog entries)
    should use this, not face.decision directly.
    """
    return "granted" if is_owner_recognized(face, settings) else "denied"
