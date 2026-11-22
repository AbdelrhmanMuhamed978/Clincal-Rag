from app.core.security import (
    create_access_token,
    decode_access_token,
    generate_refresh_token,
    hash_password,
    sha256_hex,
    verify_password,
)


def test_password_hash_roundtrip():
    hashed = hash_password("correct horse battery staple")
    assert hashed != "correct horse battery staple"
    assert verify_password("correct horse battery staple", hashed)
    assert not verify_password("wrong password", hashed)


def test_access_token_roundtrip():
    user = {"_id": "user-1", "email": "clinician@example.com"}
    token, _ = create_access_token(user)
    payload = decode_access_token(token)
    assert payload["sub"] == "user-1"
    assert payload["type"] == "access"


def test_refresh_token_is_hashed():
    raw, hashed = generate_refresh_token()
    assert raw != hashed
    assert sha256_hex(raw) == hashed


def test_tampered_access_token_is_rejected():
    user = {"_id": "user-1", "email": "clinician@example.com"}
    token, _ = create_access_token(user)
    try:
        decode_access_token(token + "x")
        raised = False
    except Exception:
        raised = True
    assert raised
