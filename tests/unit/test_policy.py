import numpy as np

from app.config import Settings
from app.pipeline.orchestrator import FaceResult
from app.pipeline.policy import effective_decision, is_owner_recognized

TEST_SECRET_KEY = "PyBRz8V6zQhK1v5jz8oYh6QhF3Y9Y1i9Xw3pQfF3g6E="
TEST_ENROLL_API_KEY = "test-enroll-api-key"


def _settings(**overrides: object) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        secret_key=TEST_SECRET_KEY,
        enroll_api_key=TEST_ENROLL_API_KEY,
        owner_identity_name="yash",
        sensitive_action_threshold=0.5,
        **overrides,  # type: ignore[arg-type]
    )


def _face(**overrides: object) -> FaceResult:
    defaults = dict(
        bbox=(0.0, 0.0, 1.0, 1.0),
        matched_name="yash",
        score=0.9,
        decision="granted",
        is_live=True,
        liveness_score=0.99,
        has_mask=False,
        mask_score=0.99,
        landmarks=np.zeros((5, 2), dtype=np.float32),
    )
    defaults.update(overrides)
    return FaceResult(**defaults)  # type: ignore[arg-type]


def test_owner_recognized_when_all_conditions_met() -> None:
    assert is_owner_recognized(_face(), _settings()) is True


def test_not_owner_when_different_name() -> None:
    assert is_owner_recognized(_face(matched_name="someone_else"), _settings()) is False


def test_not_owner_when_score_below_threshold() -> None:
    assert is_owner_recognized(_face(score=0.4), _settings()) is False


def test_not_owner_when_not_live() -> None:
    assert is_owner_recognized(_face(is_live=False), _settings()) is False


def test_not_owner_when_no_match() -> None:
    assert is_owner_recognized(_face(matched_name=None), _settings()) is False


def test_not_owner_when_masked() -> None:
    # A masked face must be denied the same way a spoofed/non-live one is --
    # otherwise a mask-based disguise could clear match+liveness and still
    # unlock the real Documents folder.
    assert is_owner_recognized(_face(has_mask=True), _settings()) is False


def test_effective_decision_granted_for_owner() -> None:
    assert effective_decision(_face(), _settings()) == "granted"


def test_effective_decision_denied_for_stranger_even_if_face_decision_says_granted() -> None:
    # face.decision reflects the separate, unvalidated match_threshold
    # placeholder -- effective_decision must not just echo it back.
    stranger = _face(matched_name="someone_else", score=0.3, decision="granted")

    assert effective_decision(stranger, _settings()) == "denied"


def test_effective_decision_denied_when_not_live() -> None:
    assert effective_decision(_face(is_live=False, decision="granted"), _settings()) == "denied"
