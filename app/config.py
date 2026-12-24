"""Central config. All thresholds/paths come from here -- nothing hardcoded
in pipeline code. Validation happens on instantiation, so a missing/invalid
.env fails at startup, not mid-request.

The OpenMP env vars that used to live here (torch/faiss/onnxruntime each
bundle their own OpenMP runtime, and loading more than one in the same
process crashes on macOS) now live in `app/__init__.py` instead, so they're
set no matter which submodule of `app` gets imported first, rather than
depending on `app.config` specifically being imported before the others.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="forbid")

    env: str = Field(default="dev")

    # Database
    database_url: str = Field(default="postgresql://postgres:postgres@localhost:5432/face_access")

    # Camera capture: an int webcam index ("0") or an rtsp:// URL
    camera_source: str = Field(default="0")

    # Model artifact locations
    model_dir: Path = Field(default=Path("./models"))

    # Real zero-FAR threshold from `python -m app.matching.threshold_sweep`,
    # run against 42 identities (yash + other_person + 40 real LFW
    # identities used as an open-set unenrolled gallery, since real
    # volunteers weren't available -- see README): 105 genuine pairs, 6111
    # unenrolled pairs (well past the ~1000+ the script flags as a minimum
    # for a meaningful measurement).
    #
    # Deliberately NOT the EER threshold (0.1457) -- EER treats a false
    # accept and a false reject as equally costly, which is the wrong
    # assumption for access control (a stranger let in is worse than a
    # legitimate user asked to try again). This value is the max unenrolled
    # pair score across all 6111 pairs, plus a small margin: the point
    # where FAR is exactly 0.0000 (zero measured false accepts) at a cost
    # of FRR=0.0095 (1 genuine pair in 105). See threshold_sweep.py's
    # _zero_far_operating_point.
    #
    # Real, but still not the spec's target (a 50-500 person population
    # enrolled and imaged on THIS camera, not curated photos + a public
    # dataset) -- re-run once that exists and replace this again.
    # Bounded because a cosine score is never below -1: a negative threshold
    # would grant access to any live, unmasked face.
    match_threshold: float = Field(default=0.3362, gt=0.0, le=1.0)

    # MLflow tracking
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")

    log_level: str = Field(default="INFO")

    # Fernet key encrypting stored embeddings at rest (spec: "encryption at
    # rest for stored embeddings and snapshot images"). Required, no
    # default -- fails fast rather than silently running unencrypted.
    # Generate one with:
    #   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    secret_key: str

    # Shared secret required (as the `X-API-Key` header) to call /enroll.
    # Required, no default -- fails fast rather than silently leaving
    # enrollment open to anyone with network access to the API. Generate one
    # with:
    #   python -c "import secrets; print(secrets.token_urlsafe(32))"
    enroll_api_key: str

    verify_rate_limit: str = Field(default="10/minute")

    # Folder auto-hidden on every wake, revealed only when the owner is
    # recognized on that specific wake -- see app/pipeline/protected_folder.py.
    # Empty by default (feature disabled) -- must be deliberately set, never
    # guessed. Uses macOS's `chflags hidden`/`nohidden` (Finder visibility
    # only, NOT chmod) specifically so this can never lock its own code away
    # the way app/pipeline/lock_documents.py's chmod-based approach could.
    protected_folder_path: str = Field(default="")

    # Separate, stricter bar than match_threshold, used by
    # app/pipeline/live_loop.py and unlock_documents.py to gate sensitive
    # local actions (revealing profile PII, opening/unlocking a folder) --
    # NOT the spec's rigorously-derived threshold either, but a provisional
    # value grounded in real measurements. Static enrollment photos scored
    # 0.65-0.91 genuine; live single-frame webcam grabs during actual
    # unlock attempts ranged 0.42-0.73 for the real owner (quick, casual
    # camera glances are noisier than curated photos) vs 0.31-0.33 for the
    # one unenrolled person tested. 0.5 sat inside the genuine range and
    # rejected legitimate attempts about half the time in practice; 0.4
    # still clears the unenrolled person's score with room to spare. Revisit
    # alongside
    # match_threshold once a real threshold sweep exists.
    sensitive_action_threshold: float = Field(default=0.4, gt=0.0, le=1.0)

    # Only this identity's recognition triggers the welcome
    # display/speech/folder-open in live_loop.py -- an explicit allowlist of
    # one, not "whoever the top FAISS match happens to be".
    owner_identity_name: str = Field(default="yash")

    # Folder to open (macOS `open`) when the owner is recognized live. Unset
    # by default -- live_loop.py skips the open-folder action entirely if
    # this is empty, rather than guessing a path.
    owner_folder_path: str = Field(default="")


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # secret_key comes from .env, not a literal arg
