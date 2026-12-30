from __future__ import annotations

import hashlib
import hmac
import secrets

API_KEY_PREFIX = "vrty_"


def generate_api_key() -> tuple[str, str]:
    """Generate a high-entropy API key and its SHA-256 hex digest."""
    raw_key = f"{API_KEY_PREFIX}{secrets.token_urlsafe(32)}"
    return raw_key, hash_api_key(raw_key)


def hash_api_key(api_key: str) -> str:
    """Return the SHA-256 hex digest of an API key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def verify_api_key(api_key: str, expected_hash: str) -> bool:
    """Constant-time verification of a plaintext API key against its stored hash."""
    candidate_hash = hash_api_key(api_key)
    return hmac.compare_digest(candidate_hash, expected_hash)
