"""Points the API at a throwaway SQLite file DB and a fresh secret key
before app.api.main is imported anywhere in this test session -- Settings
is cached on first read, and the /verify rate-limit decorator reads it at
import time, so this has to happen before any test module import, not
inside a fixture.
"""

import os
import tempfile
from pathlib import Path

from cryptography.fernet import Fernet

_tmp_dir = tempfile.mkdtemp(prefix="face_access_control_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_tmp_dir) / 'test.db'}"
os.environ["SECRET_KEY"] = Fernet.generate_key().decode()
os.environ["ENROLL_API_KEY"] = "test-enroll-api-key"
