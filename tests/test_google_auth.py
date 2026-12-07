"""Google OAuth flow tests run against mock Google endpoints."""

from contextlib import closing
import hashlib
import time
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.main import app
import google_auth


VERIFY = "a" * 64
CHALLENGE = hashlib.sha256(VERIFY.encode()).hexdigest()


@pytest.fixture
def google_client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'google.db').as_posix()}")
    monkeypatch.setattr(google_auth, "ENV_FILE", tmp_path / ".env")
    google_auth.ENV_FILE.write_text(
        "GOOGLE_CLIENT_ID=test-client.apps.googleusercontent.com\n"
        "GOOGLE_CLIENT_SECRET=test-secret\n",
        encoding="utf-8",
    )
    for key in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI", "GOOGLE_FRONTEND_URL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(google_auth, "ALLOWED_ORIGINS", ["http://localhost:5173"])
    with TestClient(app, base_url="http://127.0.0.1:8000", follow_redirects=False) as client:
        yield client


def _start(client):
    response = client.get("/api/auth/google/start", params={
        "browser_challenge": CHALLENGE, "frontend_origin": "http://localhost:5173",
    })
    assert response.status_code == 303
    params = parse_qs(urlsplit(response.headers["location"]).query)
    assert params["scope"] == ["openid email"]
    assert params["code_challenge_method"] == ["S256"]
    assert "client_secret" not in params
    assert "HttpOnly" in response.headers["set-cookie"]
    return params["state"][0]


def _callback(client, state):
    response = client.get("/api/auth/google/callback", params={"state": state, "code": "fake-provider-code"})
    assert response.status_code == 303
    url = urlsplit(response.headers["location"])
    assert url.netloc == "localhost:5173"
    return parse_qs(url.fragment)


def test_google_login_uses_verified_profile_and_one_time_handoff(google_client, monkeypatch):
    original_client = httpx.Client

    def provider(request):
        if request.url.host == "oauth2.googleapis.com":
            params = parse_qs(request.content.decode())
            assert params["grant_type"] == ["authorization_code"]
            assert params["code"] == ["fake-provider-code"]
            assert params["client_secret"] == ["test-secret"]
            assert params["code_verifier"]
            return httpx.Response(200, json={"access_token": "fake-google-token"})
        assert request.url.host == "openidconnect.googleapis.com"
        assert request.headers["Authorization"] == "Bearer fake-google-token"
        return httpx.Response(200, json={"sub": "stable-google-id", "email": "farmer@example.test", "email_verified": True})

    monkeypatch.setattr(google_auth.httpx, "Client", lambda **kwargs: original_client(transport=httpx.MockTransport(provider), **kwargs))

    identities = set()
    for _ in range(2):
        handoff = _callback(google_client, _start(google_client))
        code = handoff["google_code"][0]
        assert set(handoff) == {"google_code"}
        route = "/api/auth/google/exchange"
        assert google_client.post(route, json={"code": code, "verifier": "b" * 64}).status_code == 401
        result = google_client.post(route, json={"code": code, "verifier": VERIFY})
        assert result.status_code == 200
        account = result.json()
        assert account["email"] == "farmer@example.test" and account["role"] == "farmer"
        identities.add(account["user_id"])
        assert google_client.get("/api/farms?owned=true", headers={"Authorization": f"Bearer {account['access_token']}"}).status_code == 200
        assert google_client.post(route, json={"code": code, "verifier": VERIFY}).status_code == 401
    assert len(identities) == 1
    reset = google_client.post("/api/auth/password-reset/request", json={"email": "farmer@example.test"})
    assert reset.json() == {"status": "accepted"}


def test_google_rejects_invalid_state_and_links_existing_account_after_password_confirmation(google_client, monkeypatch):
    def unexpected(*_args):
        pytest.fail("Invalid state must reject the callback before calling Google")

    monkeypatch.setattr(google_auth, "_google_profile", unexpected)
    _start(google_client)
    assert "google_error" in _callback(google_client, "wrong-state")
    registration = google_client.post("/api/auth/register", json={
        "email": "existing@example.test", "password": "a-test-password",
    })
    assert registration.status_code == 201
    account_id = registration.json()["user_id"]
    monkeypatch.setattr(google_auth, "_google_profile", lambda *_args: ("new-google-id", "existing@example.test"))
    code = _callback(google_client, _start(google_client))["google_code"][0]
    exchange = "/api/auth/google/exchange"
    handoff = {"code": code, "verifier": VERIFY}
    assert google_client.post(exchange, json=handoff).json() == {
        "requires_password": True, "email": "existing@example.test",
    }
    assert google_client.post(exchange, json={**handoff, "password": "wrong-password"}).status_code == 401
    assert google_client.post(exchange, json={
        **handoff, "verifier": "b" * 64, "password": "a-test-password",
    }).status_code == 401
    linked = google_client.post(exchange, json={**handoff, "password": "a-test-password"})
    assert linked.status_code == 200
    assert linked.json()["user_id"] == account_id
    assert "password_hash" not in linked.json() and "link_subject" not in linked.json()
    assert google_client.post(exchange, json=handoff).status_code == 401
    new_code = _callback(google_client, _start(google_client))["google_code"][0]
    login = google_client.post(exchange, json={**handoff, "code": new_code})
    assert login.status_code == 200 and login.json()["user_id"] == account_id
    assert google_client.post("/api/auth/login", json={
        "email": "existing@example.test", "password": "a-test-password",
    }).status_code == 200


def test_matching_verified_gmail_signs_in_directly_and_revokes_unverified_access(google_client, monkeypatch):
    email = "agronexus-oauth-acceptance-test@gmail.com"
    password = "a-test-password"
    registered = google_client.post("/api/auth/register", json={"email": email, "password": password})
    assert registered.status_code == 201
    original = registered.json()
    previous_headers = {"Authorization": f"Bearer {original['access_token']}"}
    with closing(google_auth.connect()) as db, db:
        db.execute("INSERT INTO farms(farm_id,name,owner_id) VALUES (?,?,?)", ("test-farm", "Fixture Farm", original["user_id"]))
        reset_token = "test-existing-reset-token"
        db.execute(
            "INSERT INTO password_reset_tokens(token_hash,user_id,expires_at) VALUES (?,?,?)",
            (hashlib.sha256(reset_token.encode()).hexdigest(), original["user_id"], time.time() + 600),
        )
    assert google_client.get("/api/farms?owned=true", headers=previous_headers).status_code == 200

    monkeypatch.setattr(google_auth, "_google_profile", lambda *_: ("gmail-google-id", email))
    code = _callback(google_client, _start(google_client))["google_code"][0]
    route = "/api/auth/google/exchange"
    assert google_client.post(route, json={"code": code, "verifier": "b" * 64}).status_code == 401
    authenticated = google_client.post(route, json={"code": code, "verifier": VERIFY})
    assert authenticated.status_code == 200
    account = authenticated.json()
    assert account["user_id"] == original["user_id"] and "requires_password" not in account
    current_headers = {"Authorization": f"Bearer {account['access_token']}"}
    farms = google_client.get("/api/farms?owned=true", headers=current_headers)
    assert farms.status_code == 200 and [farm["farm_id"] for farm in farms.json()] == ["test-farm"]
    assert google_client.get("/api/farms?owned=true", headers=previous_headers).status_code == 401
    assert google_client.post("/api/auth/login", json={"email": email, "password": password}).status_code == 401
    assert google_client.post("/api/auth/password-reset/confirm", json={
        "token": reset_token, "password": "another-test-password",
    }).status_code == 400
    repeat_code = _callback(google_client, _start(google_client))["google_code"][0]
    repeated = google_client.post(route, json={"code": repeat_code, "verifier": VERIFY})
    assert repeated.status_code == 200 and repeated.json()["user_id"] == original["user_id"]
