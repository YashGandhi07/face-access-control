import numpy as np
import pytest

from app.embedding.enrollment import enroll_multi_shot


def test_enroll_multi_shot_averages_and_renormalizes() -> None:
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)

    result = enroll_multi_shot([a, b])

    assert np.isclose(np.linalg.norm(result), 1.0, atol=1e-6)
    assert np.allclose(result, [np.sqrt(0.5), np.sqrt(0.5)], atol=1e-6)


def test_enroll_multi_shot_single_embedding_is_unchanged() -> None:
    a = np.array([0.6, 0.8], dtype=np.float32)

    result = enroll_multi_shot([a])

    assert np.allclose(result, a, atol=1e-6)


def test_enroll_multi_shot_rejects_empty_list() -> None:
    with pytest.raises(ValueError):
        enroll_multi_shot([])
