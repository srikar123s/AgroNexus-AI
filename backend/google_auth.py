"""Google sign-in, isolated from the application's password login."""

import base64
from contextlib import closing
from dataclasses import dataclass
import hashlib
import hmac
from pathlib import Path
import secrets
import time
from urllib.parse import urlencode, urlsplit
import uuid

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse
import httpx
from pydantic import BaseModel, Field
from starlette.config import Config

from auth import create_token, verify_password
from config import ALLOWED_ORIGINS, JWT_TTL_MINUTES
from database.database import connect

router = APIRouter(prefix="/api/auth/google", tags=["auth"])
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
STATE_COOKIE = "agronexus_google_state"
CALLBACK_PATH = "/api/auth/google/callback"
GOOGLE_ONLY_PASSWORD = "!google-only"
STATE_TTL = 600
HANDOFF_TTL = 60
LINK_TTL = 300
VERIFIER_PATTERN = r"^[0-9a-f]{64}$"


@dataclass(frozen=True)
class GoogleSettings:
    client_id: str
    client_secret: str
    redirect_uri: str
    frontend_url: str


def _settings() -> GoogleSettings:
    settings = Config(ENV_FILE if ENV_FILE.is_file() else None)
    result = GoogleSettings(
        settings("GOOGLE_CLIENT_ID", default="").strip(),
        settings("GOOGLE_CLIENT_SECRET", default="").strip(),
        settings("GOOGLE_REDIRECT_URI", default="http://127.0.0.1:8000" + CALLBACK_PATH).strip(),
        settings("GOOGLE_FRONTEND_URL", default="http://localhost:5173").strip().rstrip("/"),
    )
    callback, frontend = urlsplit(result.redirect_uri), urlsplit(result.frontend_url)
    if (
        not result.client_id or not result.client_secret
        or callback.path != CALLBACK_PATH or frontend.path
        or callback.query or callback.fragment or frontend.query or frontend.fragment
        or any(
            not url.hostname or url.username is not None or url.password is not None
            or (url.scheme != "https" and (url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1")))
            for url in (callback, frontend)
        )
        or result.frontend_url not in ALLOWED_ORIGINS
    ):
        raise HTTPException(status_code=503, detail="Google sign-in setup required. Check the backend Google settings.")
    return result


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _redirect(settings: GoogleSettings, **result) -> RedirectResponse:
    return RedirectResponse(
        settings.frontend_url + "/#" + urlencode(result),
        status_code=303, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
    )


@router.get("/start")
def start(
    browser_challenge: str = Query(pattern=VERIFIER_PATTERN),
    frontend_origin: str = Query(max_length=512),
):
    settings = _settings()
    if frontend_origin != settings.frontend_url:
        raise HTTPException(status_code=400, detail="Open AgroNexus at the configured GOOGLE_FRONTEND_URL.")
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    proof = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    params = {
        "client_id": settings.client_id, "redirect_uri": settings.redirect_uri, "response_type": "code",
        "scope": "openid email", "state": state, "code_challenge": proof, "code_challenge_method": "S256",
    }
    response = RedirectResponse(
        "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params),
        status_code=303, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
    )
    response.set_cookie(
        STATE_COOKIE, f"{state}.{verifier}.{browser_challenge}", max_age=STATE_TTL,
        path=CALLBACK_PATH, httponly=True, samesite="lax",
        secure=settings.redirect_uri.startswith("https:"),
    )
    return response


def _google_profile(settings: GoogleSettings, code: str, verifier: str) -> tuple[str, str]:
    with httpx.Client(timeout=10, follow_redirects=False) as client:
        tokens = client.post("https://oauth2.googleapis.com/token", data={
            "code": code, "client_id": settings.client_id, "client_secret": settings.client_secret,
            "redirect_uri": settings.redirect_uri, "grant_type": "authorization_code", "code_verifier": verifier,
        })
        tokens.raise_for_status()
        token = tokens.json()["access_token"]
        if not isinstance(token, str) or not token:
            raise ValueError("Missing access token")
        userinfo = client.get(
            "https://openidconnect.googleapis.com/v1/userinfo", headers={"Authorization": f"Bearer {token}"},
        )
        userinfo.raise_for_status()
        profile = userinfo.json()
    subject, email = profile.get("sub"), profile.get("email")
    if (not isinstance(subject, str) or not 0 < len(subject) <= 255
            or not isinstance(email, str) or not 0 < len(email) <= 320
            or "@" not in email or profile.get("email_verified") is not True):
        raise ValueError("Google identity is incomplete or unverified")
    return subject, email.strip().lower()


def _handoff(subject: str, email: str, browser_challenge: str) -> str:
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        link_subject = None
        user = db.execute(
            "SELECT users.user_id, users.is_active FROM google_accounts JOIN users USING(user_id) WHERE google_subject = ?",
            (subject,),
        ).fetchone()
        if user:
            if not user["is_active"]:
                raise HTTPException(status_code=403, detail="This account is inactive.")
            user_id = user["user_id"]
        else:
            existing = db.execute(
                """SELECT users.user_id, is_active, google_subject FROM users
                   LEFT JOIN google_accounts USING(user_id) WHERE lower(email) = ?""",
                (email,),
            ).fetchone()
            if existing:
                if not existing["is_active"]:
                    raise HTTPException(status_code=403, detail="This account is inactive.")
                if existing["google_subject"]:
                    raise HTTPException(status_code=409, detail="This AgroNexus account is already linked to a different Google account.")
                user_id = existing["user_id"]
                link_subject = subject
            else:
                user_id = str(uuid.uuid4())
                db.execute("INSERT INTO users(user_id,email,password_hash) VALUES (?,?,?)", (user_id, email, GOOGLE_ONLY_PASSWORD))
                db.execute("INSERT INTO google_accounts(google_subject,user_id) VALUES (?,?)", (subject, user_id))
        code = secrets.token_urlsafe(32)
        now = time.time()
        db.execute("DELETE FROM google_login_handoffs WHERE expires_at <= ?", (now,))
        db.execute(
            """INSERT INTO google_login_handoffs(code_hash,user_id,browser_challenge,link_subject,expires_at)
               VALUES (?,?,?,?,?)""",
            (_digest(code), user_id, browser_challenge, link_subject, now + (LINK_TTL if link_subject else HANDOFF_TTL)),
        )
    return code


@router.get("/callback")
def callback(request: Request, state: str = "", code: str = "", error: str = ""):
    settings = _settings()
    try:
        expected, verifier, browser_challenge = request.cookies.get(STATE_COOKIE, "").split(".")
        if not state or not state.isascii() or not hmac.compare_digest(expected, state) or not code or error:
            raise ValueError("Invalid callback")
        subject, email = _google_profile(settings, code, verifier)
        response = _redirect(settings, google_code=_handoff(subject, email, browser_challenge))
    except HTTPException as exc:
        response = _redirect(settings, google_error=exc.detail)
    except (ValueError, KeyError, TypeError, AttributeError, httpx.HTTPError):
        response = _redirect(settings, google_error="Google sign-in could not be completed. Please try again.")
    response.delete_cookie(STATE_COOKIE, path=CALLBACK_PATH, secure=settings.redirect_uri.startswith("https:"),
                           httponly=True, samesite="lax")
    return response


class GoogleHandoff(BaseModel):
    code: str = Field(min_length=1, max_length=128)
    verifier: str = Field(pattern=VERIFIER_PATTERN)
    password: str | None = Field(default=None, min_length=8, max_length=128)


@router.post("/exchange")
def exchange(payload: GoogleHandoff):
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        code_hash = _digest(payload.code)
        user = db.execute(
            """SELECT users.user_id, email, username, phone, role, password_hash, link_subject, session_version
               FROM google_login_handoffs
               JOIN users USING(user_id)
               WHERE code_hash = ? AND browser_challenge = ? AND expires_at > ? AND is_active = 1""",
            (code_hash, _digest(payload.verifier), time.time()),
        ).fetchone()
        if not user:
            raise HTTPException(status_code=401, detail="Google sign-in expired. Please start again.")
        session_version = user["session_version"]
        if user["link_subject"] is not None:
            # Gmail is Google's own mailbox namespace. Third-party addresses and
            # privileged accounts still need proof of the existing app credential.
            direct = user["role"] == "farmer" and user["email"].casefold().endswith("@gmail.com")
            if not direct and payload.password is None:
                return JSONResponse(
                    {"requires_password": True, "email": user["email"]}, headers={"Cache-Control": "no-store"},
                )
            if not direct and not verify_password(payload.password, user["password_hash"]):
                raise HTTPException(status_code=401, detail="Incorrect AgroNexus password.")
            if db.execute(
                "SELECT 1 FROM google_accounts WHERE user_id = ? OR google_subject = ?",
                (user["user_id"], user["link_subject"]),
            ).fetchone():
                raise HTTPException(status_code=409, detail="The Google link changed. Please start Google sign-in again.")
            db.execute(
                "INSERT INTO google_accounts(google_subject,user_id) VALUES (?,?)",
                (user["link_subject"], user["user_id"]),
            )
            if direct:
                # Without prior email verification, the legacy password could
                # belong to someone who registered another person's address.
                session_version += 1
                db.execute(
                    "UPDATE users SET password_hash = ?, session_version = ? WHERE user_id = ?",
                    (GOOGLE_ONLY_PASSWORD, session_version, user["user_id"]),
                )
                db.execute("DELETE FROM password_reset_tokens WHERE user_id = ?", (user["user_id"],))
                db.execute("DELETE FROM google_login_handoffs WHERE user_id = ?", (user["user_id"],))
        db.execute("DELETE FROM google_login_handoffs WHERE code_hash = ?", (code_hash,))
        token = create_token(user["user_id"], user["role"], JWT_TTL_MINUTES * 60, session_version=session_version)
    account = {field: user[field] for field in ("user_id", "email", "username", "phone", "role")}
    return JSONResponse({**account, "access_token": token}, headers={"Cache-Control": "no-store"})
