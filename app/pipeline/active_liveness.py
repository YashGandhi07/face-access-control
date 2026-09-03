"""Active liveness challenge: requires observed head movement across a
short rolling window before granting -- a printed photo held rigidly still
can't produce this, closing a real gap the passive MiniFASNet check alone
doesn't (its presentation-attack catch rate on this camera hasn't been
measured). Per FACE_DETECTION.md section 4: "add active liveness
(blink/head-turn challenge) as a second factor."

Uses only the 5-point landmarks already available from detection -- no new
model, no new failure mode from an unvalidated blink detector. Tracks the
nose's horizontal offset from the eye-midpoint, normalized by inter-eye
distance (a scale-invariant head-yaw proxy: near 0 facing forward, more
negative/positive as the head turns), over a rolling time window, and
requires its range to exceed a noise threshold -- i.e. an actual head turn,
not just natural micro-jitter from holding still.

Not a defense against a spoof attacker who deliberately tilts/rotates a
photo or screen to fake the motion -- that's a materially harder attack to
pull off convincingly than holding a photo still, so this still raises the
bar, but it is not unbeatable.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

DEFAULT_WINDOW_SECONDS = 3.0
DEFAULT_MIN_MOVEMENT = 0.06


def yaw_proxy(landmarks: NDArray[np.float32]) -> float:
    """landmarks: 5x2 [left_eye, right_eye, nose, left_mouth, right_mouth]."""
    left_eye, right_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    inter_eye_dist = float(np.linalg.norm(right_eye - left_eye))
    if inter_eye_dist < 1e-6:
        return 0.0
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2
    return float((nose[0] - eye_mid_x) / inter_eye_dist)


@dataclass
class ActiveLivenessTracker:
    window_seconds: float = DEFAULT_WINDOW_SECONDS
    min_movement: float = DEFAULT_MIN_MOVEMENT
    _samples: deque[tuple[float, float]] = field(default_factory=deque, init=False)

    def update(self, landmarks: NDArray[np.float32], t: float) -> None:
        self._samples.append((t, yaw_proxy(landmarks)))
        cutoff = t - self.window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def has_moved_enough(self) -> bool:
        if len(self._samples) < 2:
            return False
        values = [v for _, v in self._samples]
        return (max(values) - min(values)) >= self.min_movement

    def progress(self) -> float:
        """0..1, how much of min_movement has been observed so far -- for a
        'keep turning...' progress indicator."""
        if len(self._samples) < 2:
            return 0.0
        values = [v for _, v in self._samples]
        span = max(values) - min(values)
        return min(1.0, span / self.min_movement)

    def reset(self) -> None:
        self._samples.clear()
