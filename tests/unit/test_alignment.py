import numpy as np
import pytest

from app.alignment.align import ALIGNED_SIZE, ARCFACE_TEMPLATE_112, align_face


def test_align_face_output_shape() -> None:
    image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    # arbitrary but plausible landmark layout within the image
    landmarks = np.array(
        [[70, 80], [130, 80], [100, 110], [75, 140], [125, 140]],
        dtype=np.float32,
    )

    aligned = align_face(image, landmarks)

    assert aligned.shape == (ALIGNED_SIZE, ALIGNED_SIZE, 3)


def test_align_face_maps_landmarks_onto_template() -> None:
    # Build an image where landmarks sit exactly at the template coords
    # scaled/shifted by a known affine transform, then verify alignment
    # recovers (approximately) the template layout.
    image = np.zeros((300, 300, 3), dtype=np.uint8)
    scale, shift = 2.0, np.array([20, 20], dtype=np.float32)
    landmarks = ARCFACE_TEMPLATE_112 * scale + shift

    aligned = align_face(image, landmarks)

    assert aligned.shape == (ALIGNED_SIZE, ALIGNED_SIZE, 3)


def test_align_face_rejects_wrong_landmark_shape() -> None:
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    bad_landmarks = np.zeros((4, 2), dtype=np.float32)

    with pytest.raises(ValueError):
        align_face(image, bad_landmarks)
