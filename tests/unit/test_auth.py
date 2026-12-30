from __future__ import annotations

from app.security.auth import API_KEY_PREFIX, generate_api_key, hash_api_key, verify_api_key


def test_generate_and_verify_api_key() -> None:
    raw, digest = generate_api_key()
    assert raw.startswith(API_KEY_PREFIX)
    assert len(digest) == 64
    assert hash_api_key(raw) == digest
    assert verify_api_key(raw, digest) is True
    assert verify_api_key(raw + "x", digest) is False
