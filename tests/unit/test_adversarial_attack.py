"""Unit tests for the pieces of app/security/adversarial_attack.py that
don't need real models loaded -- the full attack (real detector/embedder,
hundreds of queries) is exercised as a real run, not a unit test; see the
module's own docstring and README for the actual measured results
(0% transfer success, 41.2% black-box query success, dropping to 35.3%
after JPEG mitigation).
"""

import numpy as np

from app.security.adversarial_attack import _jpeg_recompress, _parse_rate_limit


def test_parse_rate_limit_per_minute() -> None:
    assert _parse_rate_limit("10/minute") == 10.0


def test_parse_rate_limit_per_second() -> None:
    assert _parse_rate_limit("2/second") == 120.0


def test_parse_rate_limit_per_hour() -> None:
    assert _parse_rate_limit("120/hour") == 2.0


def test_parse_rate_limit_unrecognized_format_returns_none() -> None:
    assert _parse_rate_limit("garbage") is None


def test_jpeg_recompress_returns_same_shape_image() -> None:
    crop = np.random.default_rng(0).integers(0, 255, size=(112, 112, 3), dtype=np.uint8)

    recompressed = _jpeg_recompress(crop, quality=75)

    assert recompressed.shape == crop.shape
    assert recompressed.dtype == np.uint8
