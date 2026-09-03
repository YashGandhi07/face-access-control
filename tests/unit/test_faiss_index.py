import numpy as np
import pytest

from app.matching.faiss_index import FaceIndex


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.array(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_search_returns_nearest_by_cosine_similarity() -> None:
    index = FaceIndex(dim=2)
    index.add("alice", _unit([1.0, 0.0]))
    index.add("bob", _unit([0.0, 1.0]))

    results = index.search(_unit([0.9, 0.1]), k=1)

    assert results[0][0] == "alice"
    assert results[0][1] == pytest.approx(1.0, abs=0.2)


def test_search_on_empty_index_returns_empty() -> None:
    index = FaceIndex(dim=2)

    assert index.search(_unit([1.0, 0.0])) == []


def test_add_rejects_wrong_dimension() -> None:
    index = FaceIndex(dim=2)

    with pytest.raises(ValueError):
        index.add("alice", np.array([1.0, 0.0, 0.0], dtype=np.float32))


def test_len_tracks_number_added() -> None:
    index = FaceIndex(dim=2)
    index.add("alice", _unit([1.0, 0.0]))
    index.add("bob", _unit([0.0, 1.0]))

    assert len(index) == 2


def test_clear_resets_index_to_empty() -> None:
    index = FaceIndex(dim=2)
    index.add("alice", _unit([1.0, 0.0]))
    index.add("bob", _unit([0.0, 1.0]))

    index.clear()

    assert len(index) == 0
    assert index.search(_unit([1.0, 0.0])) == []


def test_reload_without_clear_would_duplicate_but_clear_prevents_it() -> None:
    # Regression test for the bug where repeated index rebuilds (e.g.
    # index_loader.load_index_and_profiles called on every wake event by
    # wake_watcher.py) silently accumulated duplicate vectors forever.
    index = FaceIndex(dim=2)
    for _ in range(5):  # simulate 5 rebuild cycles
        index.clear()
        index.add("alice", _unit([1.0, 0.0]))

    assert len(index) == 1
