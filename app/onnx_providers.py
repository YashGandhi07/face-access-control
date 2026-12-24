"""Chooses ONNX Runtime execution providers that exist on this machine.

insightface 2.x raises when CoreML is requested but unavailable, instead of
falling back to CPU, so a fixed CoreML-first list fails on Linux and in Docker.
"""

import onnxruntime as ort

_PREFERRED = ("CoreMLExecutionProvider", "CPUExecutionProvider")


def available_providers() -> list[str]:
    installed = ort.get_available_providers()
    return [provider for provider in _PREFERRED if provider in installed]
