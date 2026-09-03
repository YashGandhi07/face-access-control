import numpy as np
from cryptography.fernet import Fernet

from app.db.crypto import EmbeddingCipher


def test_encrypt_decrypt_round_trip() -> None:
    key = Fernet.generate_key().decode()
    cipher = EmbeddingCipher(key)
    embedding = np.random.default_rng(0).random(512).astype(np.float32)

    ciphertext = cipher.encrypt(embedding)
    decrypted = cipher.decrypt(ciphertext)

    assert ciphertext != embedding.tobytes()
    assert np.array_equal(decrypted, embedding)


def test_different_keys_produce_different_ciphertext() -> None:
    embedding = np.ones(8, dtype=np.float32)
    cipher_a = EmbeddingCipher(Fernet.generate_key().decode())
    cipher_b = EmbeddingCipher(Fernet.generate_key().decode())

    assert cipher_a.encrypt(embedding) != cipher_b.encrypt(embedding)


def test_encrypt_decrypt_json_round_trip() -> None:
    cipher = EmbeddingCipher(Fernet.generate_key().decode())
    profile = {"address": "123 Main St", "drivers_license": "D1234567"}

    ciphertext = cipher.encrypt_json(profile)
    decrypted = cipher.decrypt_json(ciphertext)

    assert b"123 Main St" not in ciphertext
    assert decrypted == profile
