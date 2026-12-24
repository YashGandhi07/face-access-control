import onnxruntime as ort
import pytest

from app.onnx_providers import available_providers


def test_prefers_coreml_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CPUExecutionProvider", "CoreMLExecutionProvider"]
    )

    assert available_providers() == ["CoreMLExecutionProvider", "CPUExecutionProvider"]


def test_uses_cpu_alone_when_coreml_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["AzureExecutionProvider", "CPUExecutionProvider"]
    )

    assert available_providers() == ["CPUExecutionProvider"]
