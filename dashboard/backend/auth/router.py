"""Auth endpoints: register, login, logout, verify, password reset, OAuth, refresh."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import random
import secrets
import string
from datetime import datetime, timedelta, timezone

import bcrypt as _bcrypt
from fastapi import APIRouter, BackgroundTasks, Cookie, Depends, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, EmailStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from dashboard.backend.auth import oauth as oauth_helpers
from dashboard.backend.auth.deps import get_current_user, load_admins
from dashboard.backend.auth.email import send_password_reset, send_verification_code, _smtp_configured
from dashboard.backend.auth.jwt import create_access_token
from dashboard.backend.database import get_db
from dashboard.backend.models import EmailVerification, PasswordReset, RefreshToken, User

log = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


def _hash_password(password: str) -> str:
    return _bcrypt.hashpw(password.encode(), _bcrypt.gensalt()).decode()


def _verify_password(password: str, hashed: str) -> bool:
    return _bcrypt.checkpw(password.encode(), hashed.encode())

REFRESH_EXPIRE_DAYS = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "365"))
_COOKIE = "refresh_token"


def _frontend_url() -> str:
    return os.getenv("FRONTEND_URL", "http://localhost:5173")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _gen_code() -> str:
    return "".join(random.choices(string.digits, k=6))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _set_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        _COOKIE,
        token,
        httponly=True,
        secure=False,   # set True behind HTTPS in production
        samesite="lax",
        max_age=REFRESH_EXPIRE_DAYS * 86400,
        path="/",
    )


def _clear_cookie(response: Response) -> None:
    response.delete_cookie(_COOKIE, path="/")


def _user_dict(user: User, is_admin: bool) -> dict:
    return {
        "id": user.id,
        "email": user.email,
        "displayName": user.display_name,
        "avatarUrl": user.avatar_url,
        "isAdmin": is_admin,
        "isVerified": user.is_email_verified,
        "hasPassword": user.password_hash is not None,
        "googleLinked": user.google_id is not None,
    }


async def _store_refresh(db: AsyncSession, user_id: str, user_agent: str | None) -> str:
    raw = secrets.token_urlsafe(48)
    rt = RefreshToken(
        user_id=user_id,
        token_hash=_hash(raw),
        expires_at=_utcnow() + timedelta(days=REFRESH_EXPIRE_DAYS),
        user_agent=user_agent,
    )
    db.add(rt)
    await db.commit()
    return raw


async def _issue(db: AsyncSession, user: User, request: Request, response: Response) -> dict:
    """Issue access + refresh tokens, update last_login, return response payload."""
    # Auto-verify email when SMTP is not configured (dev/local mode)
    if not user.is_email_verified and not _smtp_configured():
        user.is_email_verified = True
    is_admin = user.email in load_admins()
    access = create_access_token(user.id, is_admin)
    raw_refresh = await _store_refresh(db, user.id, request.headers.get("user-agent"))
    _set_cookie(response, raw_refresh)
    user.last_login = _utcnow()
    await db.commit()
    return {
        "access_token": access,
        "token_type": "bearer",
        "user": _user_dict(user, is_admin),
    }


# ── Auth config (which OAuth providers are available) ──────────────────────────

@router.get("/config")
async def auth_config():
    return {
        "google": oauth_helpers.google_configured(),
    }


# ── Register ───────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str
    display_name: str | None = None


async def _send_verification_bg(email: str, code: str) -> None:
    try:
        await send_verification_code(email, code)
    except Exception:
        log.warning("Failed to send verification email to %s", email, exc_info=True)


@router.post("/register", status_code=201)
async def register(
    body: RegisterRequest,
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    existing = await db.execute(select(User).where(User.email == body.email))
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Email already registered")
    if len(body.password) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters")

    # bcrypt is CPU-bound — run in thread pool so the event loop isn't blocked
    password_hash = await asyncio.to_thread(_hash_password, body.password)

    # Auto-verify when SMTP is not configured (local/dev mode)
    smtp_available = _smtp_configured()

    user = User(
        email=body.email,
        password_hash=password_hash,
        display_name=body.display_name or body.email.split("@")[0],
        is_email_verified=not smtp_available,
    )
    db.add(user)
    await db.flush()

    if smtp_available:
        code = _gen_code()
        ev = EmailVerification(
            user_id=user.id,
            code=code,
            expires_at=_utcnow() + timedelta(minutes=10),
            purpose="register",
        )
        db.add(ev)
        await db.commit()
        background_tasks.add_task(_send_verification_bg, body.email, code)
        result = await _issue(db, user, request, response)
        result["message"] = "Check your email for a 6-digit verification code."
    else:
        await db.commit()
        result = await _issue(db, user, request, response)
        result["message"] = "Account created successfully."

    return result


# ── Login ──────────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    email: EmailStr
    password: str


@router.post("/login")
async def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(User).where(User.email == body.email, User.is_active == True)
    )
    user = result.scalar_one_or_none()
    if not user or not user.password_hash:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    # bcrypt verify is CPU-bound — run in thread pool
    password_ok = await asyncio.to_thread(_verify_password, body.password, user.password_hash)
    if not password_ok:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return await _issue(db, user, request, response)


# ── Logout ─────────────────────────────────────────────────────────────────────

@router.post("/logout")
async def logout(
    response: Response,
    refresh_token: str | None = Cookie(default=None),
    db: AsyncSession = Depends(get_db),
):
    if refresh_token:
        result = await db.execute(
            select(RefreshToken).where(RefreshToken.token_hash == _hash(refresh_token))
        )
        rt = result.scalar_one_or_none()
        if rt:
            rt.revoked = True
            await db.commit()
    _clear_cookie(response)
    return {"message": "Logged out"}


# ── Verify email ───────────────────────────────────────────────────────────────

class VerifyEmailRequest(BaseModel):
    code: str


@router.post("/verify-email")
async def verify_email(
    body: VerifyEmailRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if current_user.is_email_verified:
        return {"message": "Email already verified"}
    result = await db.execute(
        select(EmailVerification).where(
            EmailVerification.user_id == current_user.id,
            EmailVerification.code == body.code,
            EmailVerification.used == False,
            EmailVerification.purpose == "register",
        )
    )
    ev = result.scalar_one_or_none()
    if not ev or ev.expires_at < _utcnow():
        raise HTTPException(status_code=400, detail="Invalid or expired code")
    ev.used = True
    current_user.is_email_verified = True
    await db.commit()
    return {"message": "Email verified"}


@router.post("/resend-verification")
async def resend_verification(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if current_user.is_email_verified:
        raise HTTPException(status_code=400, detail="Email already verified")
    code = _gen_code()
    ev = EmailVerification(
        user_id=current_user.id,
        code=code,
        expires_at=_utcnow() + timedelta(minutes=10),
        purpose="register",
    )
    db.add(ev)
    await db.commit()
    await send_verification_code(current_user.email, code)
    return {"message": "Verification code resent"}


# ── Password reset ─────────────────────────────────────────────────────────────

class ForgotPasswordRequest(BaseModel):
    email: EmailStr


@router.post("/forgot-password")
async def forgot_password(body: ForgotPasswordRequest, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(User).where(User.email == body.email, User.is_active == True)
    )
    user = result.scalar_one_or_none()
    # Always return success to prevent email enumeration
    if user and user.password_hash:
        token = secrets.token_urlsafe(48)
        pr = PasswordReset(
            user_id=user.id,
            token=token,
            expires_at=_utcnow() + timedelta(hours=1),
        )
        db.add(pr)
        await db.commit()
        try:
            await send_password_reset(body.email, token)
        except Exception:
            log.warning("Failed to send password reset email to %s", body.email, exc_info=True)
    return {"message": "If that email exists, a reset link has been sent"}


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str


@router.post("/reset-password")
async def reset_password(body: ResetPasswordRequest, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(PasswordReset).where(
            PasswordReset.token == body.token,
            PasswordReset.used == False,
        )
    )
    pr = result.scalar_one_or_none()
    if not pr or pr.expires_at < _utcnow():
        raise HTTPException(status_code=400, detail="Invalid or expired reset token")
    if len(body.new_password) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters")

    pr.used = True
    user_result = await db.execute(select(User).where(User.id == pr.user_id))
    user = user_result.scalar_one()
    user.password_hash = await asyncio.to_thread(_hash_password, body.new_password)

    # Revoke all sessions (force re-login everywhere)
    tokens_result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.user_id == user.id,
            RefreshToken.revoked == False,
        )
    )
    for rt in tokens_result.scalars().all():
        rt.revoked = True
    await db.commit()
    return {"message": "Password reset successful. Please log in with your new password."}


# ── Current user ───────────────────────────────────────────────────────────────

@router.get("/me")
async def me(current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    if not current_user.is_email_verified and not _smtp_configured():
        current_user.is_email_verified = True
        await db.commit()
    return _user_dict(current_user, current_user.email in load_admins())


# ── Refresh token rotation ─────────────────────────────────────────────────────

@router.post("/refresh")
async def refresh(
    request: Request,
    response: Response,
    refresh_token: str | None = Cookie(default=None),
    db: AsyncSession = Depends(get_db),
):
    if not refresh_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="No refresh token")

    result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.token_hash == _hash(refresh_token),
            RefreshToken.revoked == False,
        )
    )
    rt = result.scalar_one_or_none()
    if not rt or rt.expires_at < _utcnow():
        _clear_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired")

    user_result = await db.execute(
        select(User).where(User.id == rt.user_id, User.is_active == True)
    )
    user = user_result.scalar_one_or_none()
    if not user:
        _clear_cookie(response)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")

    # Issue new access token only — refresh token stays valid until expiry (no rotation)
    # This prevents logout caused by concurrent refresh calls (e.g. React Strict Mode in dev)
    is_admin = user.email in load_admins()
    if not user.is_email_verified and not _smtp_configured():
        user.is_email_verified = True
    user.last_login = _utcnow()
    await db.commit()
    access = create_access_token(user.id, is_admin)
    return {
        "access_token": access,
        "token_type": "bearer",
        "user": _user_dict(user, is_admin),
    }


# ── Google OAuth ───────────────────────────────────────────────────────────────

@router.get("/google")
async def google_login():
    if not oauth_helpers.google_configured():
        return RedirectResponse(f"{_frontend_url()}/login?error=google_not_configured")
    state = secrets.token_urlsafe(16)
    return RedirectResponse(oauth_helpers.google_auth_url(state))


@router.get("/google/callback")
async def google_callback(
    request: Request,
    response: Response,
    code: str | None = None,
    error: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    if error or not code:
        log.warning("Google OAuth callback error: %s", error)
        return RedirectResponse(f"{_frontend_url()}/login?error=google_oauth_cancelled")
    try:
        info = await oauth_helpers.google_exchange_code(code)
    except Exception:
        log.exception("Google OAuth error")
        return RedirectResponse(f"{_frontend_url()}/login?error=google_oauth_failed")

    google_id = info.get("sub", "")
    email = info.get("email", "")
    name = info.get("name", "")
    avatar = info.get("picture", "")

    # Find by google_id first, then by email (link existing account)
    result = await db.execute(select(User).where(User.google_id == google_id))
    user = result.scalar_one_or_none()
    if not user and email:
        result = await db.execute(select(User).where(User.email == email))
        user = result.scalar_one_or_none()

    if user:
        if not user.google_id:
            user.google_id = google_id
        if not user.avatar_url and avatar:
            user.avatar_url = avatar
    else:
        user = User(
            email=email,
            google_id=google_id,
            display_name=name,
            avatar_url=avatar,
            is_email_verified=True,
        )
        db.add(user)
        await db.flush()

    await db.commit()
    tokens = await _issue(db, user, request, response)
    return RedirectResponse(f"{_frontend_url()}?access_token={tokens['access_token']}")
