"""Tests hide_folder/reveal_folder against a throwaway temp directory --
NEVER the real ~/Desktop or any real user folder.

Exercises the real `chflags` binary rather than mocking subprocess, so
these are skipped outside macOS (CI runs ubuntu-latest, where `chflags`
doesn't exist) rather than faked into passing.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from app.pipeline.protected_folder import hide_folder, reveal_folder

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin", reason="chflags is macOS-only; protected_folder.py is a macOS feature"
)


def _is_hidden(path: Path) -> bool:
    result = subprocess.run(["ls", "-ldO", str(path)], capture_output=True, text=True, check=True)
    return "hidden" in result.stdout


def test_hide_folder_sets_hidden_flag(tmp_path: Path) -> None:
    target = tmp_path / "secret"
    target.mkdir()

    hide_folder(target)

    assert _is_hidden(target) is True


def test_reveal_folder_clears_hidden_flag(tmp_path: Path) -> None:
    target = tmp_path / "secret"
    target.mkdir()
    hide_folder(target)
    assert _is_hidden(target) is True

    reveal_folder(target)

    assert _is_hidden(target) is False
