"""Symmetric encryption at rest (spec SWE requirement). Fernet
(AES-128-CBC + HMAC) is sufficient here -- embeddings and profile fields
are small blobs, not a high-throughput encryption workload.

Also used for the optional profile fields an identity can be enrolled
with (address, ID numbers, etc. -- whatever the caller provides) since
those are at least as sensitive as the embedding itself and deserve the
same at-rest protection.
"""

import json
from typing import Any

import numpy as np
from cryptography.fernet import Fernet
from numpy.typing import NDArray


class EmbeddingCipher:
    def __init__(self, secret_key: str) -> None:
        self._fernet = Fernet(secret_key.encode())

    def encrypt(self, embedding: NDArray[np.float32]) -> bytes:
        return self._fernet.encrypt(embedding.tobytes())

    def decrypt(self, ciphertext: bytes) -> NDArray[np.float32]:
        raw = self._fernet.decrypt(ciphertext)
        return np.frombuffer(raw, dtype=np.float32).copy()

    def encrypt_json(self, data: dict[str, Any]) -> bytes:
        return self._fernet.encrypt(json.dumps(data).encode())

    def decrypt_json(self, ciphertext: bytes) -> dict[str, Any]:
        raw = self._fernet.decrypt(ciphertext)
        result: dict[str, Any] = json.loads(raw.decode())
        return result
