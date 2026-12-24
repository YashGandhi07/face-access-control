from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings

TEST_SECRET_KEY = "PyBRz8V6zQhK1v5jz8oYh6QhF3Y9Y1i9Xw3pQfF3g6E="
TEST_ENROLL_API_KEY = "test-enroll-api-key"


def test_settings_loads_with_defaults() -> None:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, secret_key=TEST_SECRET_KEY, enroll_api_key=TEST_ENROLL_API_KEY
    )

    assert settings.env == "dev"
    assert settings.camera_source == "0"


def test_settings_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            secret_key=TEST_SECRET_KEY,
            enroll_api_key=TEST_ENROLL_API_KEY,
            not_a_real_field="x",
        )


def test_settings_requires_secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Other test modules (e.g. tests/integration/conftest.py) may set
    # SECRET_KEY/ENROLL_API_KEY in the real process environment -- clear
    # them so this test actually exercises the missing-field case rather
    # than picking those up.
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.setenv("ENROLL_API_KEY", TEST_ENROLL_API_KEY)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_requires_enroll_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENROLL_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, secret_key=TEST_SECRET_KEY)  # type: ignore[call-arg]


@pytest.mark.parametrize("field", ["match_threshold", "sensitive_action_threshold"])
@pytest.mark.parametrize("value", [-2.0, 0.0, 1.5])
def test_settings_rejects_thresholds_that_cannot_discriminate(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            secret_key=TEST_SECRET_KEY,
            enroll_api_key=TEST_ENROLL_API_KEY,
            **{field: value},
        )


def test_env_example_keeps_the_measured_match_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MATCH_THRESHOLD", raising=False)
    env_example = Path(__file__).resolve().parents[2] / ".env.example"

    settings = Settings(  # type: ignore[call-arg]
        _env_file=env_example, secret_key=TEST_SECRET_KEY, enroll_api_key=TEST_ENROLL_API_KEY
    )

    assert settings.match_threshold == Settings.model_fields["match_threshold"].default
