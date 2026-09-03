import numpy as np

from app.pipeline.active_liveness import ActiveLivenessTracker, yaw_proxy


def _landmarks(nose_x: float) -> np.ndarray:
    # left_eye, right_eye, nose, left_mouth, right_mouth -- eyes fixed 40px
    # apart, only nose_x varies, to isolate the yaw proxy's sensitivity
    return np.array(
        [[40.0, 50.0], [80.0, 50.0], [nose_x, 70.0], [45.0, 90.0], [75.0, 90.0]],
        dtype=np.float32,
    )


def test_yaw_proxy_zero_when_nose_centered() -> None:
    assert yaw_proxy(_landmarks(nose_x=60.0)) == 0.0


def test_yaw_proxy_positive_when_nose_shifted_right() -> None:
    assert yaw_proxy(_landmarks(nose_x=70.0)) > 0


def test_yaw_proxy_negative_when_nose_shifted_left() -> None:
    assert yaw_proxy(_landmarks(nose_x=50.0)) < 0


def test_yaw_proxy_handles_degenerate_eyes_without_crashing() -> None:
    degenerate = np.array(
        [[50.0, 50.0], [50.0, 50.0], [50.0, 70.0], [45.0, 90.0], [75.0, 90.0]],
        dtype=np.float32,
    )
    assert yaw_proxy(degenerate) == 0.0


def test_tracker_not_enough_movement_from_single_sample() -> None:
    tracker = ActiveLivenessTracker()
    tracker.update(_landmarks(nose_x=60.0), t=0.0)

    assert tracker.has_moved_enough() is False


def test_tracker_not_enough_movement_when_static() -> None:
    tracker = ActiveLivenessTracker(window_seconds=1.5, min_movement=0.06)
    for i in range(10):
        tracker.update(_landmarks(nose_x=60.0), t=i * 0.1)

    assert tracker.has_moved_enough() is False


def test_tracker_enough_movement_on_deliberate_turn() -> None:
    tracker = ActiveLivenessTracker(window_seconds=1.5, min_movement=0.06)
    # nose sweeps from centered (60) to noticeably right (75) over ~1s --
    # a real head turn, not jitter
    for i, nose_x in enumerate([60.0, 62.0, 66.0, 70.0, 75.0]):
        tracker.update(_landmarks(nose_x=nose_x), t=i * 0.2)

    assert tracker.has_moved_enough() is True


def test_tracker_ignores_samples_outside_window() -> None:
    tracker = ActiveLivenessTracker(window_seconds=0.5, min_movement=0.06)
    tracker.update(_landmarks(nose_x=50.0), t=0.0)  # will fall out of window
    tracker.update(_landmarks(nose_x=60.0), t=2.0)
    tracker.update(_landmarks(nose_x=60.5), t=2.1)

    assert tracker.has_moved_enough() is False


def test_tracker_reset_clears_samples() -> None:
    tracker = ActiveLivenessTracker(window_seconds=1.5, min_movement=0.06)
    for i, nose_x in enumerate([60.0, 75.0]):
        tracker.update(_landmarks(nose_x=nose_x), t=i * 0.2)
    assert tracker.has_moved_enough() is True

    tracker.reset()

    assert tracker.has_moved_enough() is False


def test_tracker_progress_reflects_partial_movement() -> None:
    tracker = ActiveLivenessTracker(window_seconds=1.5, min_movement=0.1)
    tracker.update(_landmarks(nose_x=60.0), t=0.0)
    tracker.update(_landmarks(nose_x=62.0), t=0.1)  # small shift, ~half of min_movement

    progress = tracker.progress()

    assert 0.0 < progress < 1.0
