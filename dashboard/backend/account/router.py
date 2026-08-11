"""Account management endpoints: profile, password, email change, sessions, delete."""
from __future__ import annotations

import logging
import random
import string
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from dashboard.backend.auth.deps import get_current_user
from dashboard.backend.auth.email import send_verification_code
from dashboard.backend.database import get_db
from dashboard.backend.models import EmailVerification, RefreshToken, User

log = logging.getLogger(__name__)
router = APIRouter(prefix="/account", tags=["account"])
pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")


def _utcnow() -> datetime:
    return datetime.utcnow()


# ── Profile ────────────────────────────────────────────────────────────────────

@router.get("/profile")
async def get_profile(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "email": current_user.email,
        "displayName": current_user.display_name,
        "avatarUrl": current_user.avatar_url,
        "isVerified": current_user.is_email_verified,
        "hasPassword": current_user.password_hash is not None,
        "googleLinked": current_user.google_id is not None,
    }


class UpdateProfileRequest(BaseModel):
    display_name: str | None = None
    avatar_url: str | None = None


@router.put("/profile")
async def update_profile(
    body: UpdateProfileRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if body.display_name is not None:
        current_user.display_name = body.display_name
    if body.avatar_url is not None:
        current_user.avatar_url = body.avatar_url
    await db.commit()
    return {"message": "Profile updated"}


# ── Password ───────────────────────────────────────────────────────────────────

class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


@router.put("/password")
async def change_password(
    body: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if not current_user.password_hash:
        raise HTTPException(status_code=400, detail="No password set (OAuth-only account)")
    if not pwd_ctx.verify(body.current_password, current_user.password_hash):
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    if len(body.new_password) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters")

    current_user.password_hash = pwd_ctx.hash(body.new_password)

    # Revoke all other sessions
    tokens_result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.user_id == current_user.id,
            RefreshToken.revoked == False,
        )
    )
    for rt in tokens_result.scalars().all():
        rt.revoked = True
    await db.commit()
    return {"message": "Password changed. Other sessions have been signed out."}


# ── Email change ───────────────────────────────────────────────────────────────

class ChangeEmailRequest(BaseModel):
    new_email: EmailStr


@router.post("/change-email")
async def change_email(
    body: ChangeEmailRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    existing = await db.execute(select(User).where(User.email == body.new_email))
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Email already in use")

    code = "".join(random.choices(string.digits, k=6))
    current_user.pending_email = body.new_email
    ev = EmailVerification(
        user_id=current_user.id,
        code=code,
        expires_at=_utcnow() + timedelta(minutes=10),
        purpose="change_email",
    )
    db.add(ev)
    await db.commit()
    await send_verification_code(body.new_email, code)
    return {"message": "Verification code sent to new email"}


class VerifyEmailChangeRequest(BaseModel):
    code: str


@router.post("/verify-email-change")
async def verify_email_change(
    body: VerifyEmailChangeRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if not current_user.pending_email:
        raise HTTPException(status_code=400, detail="No pending email change")
    result = await db.execute(
        select(EmailVerification).where(
            EmailVerification.user_id == current_user.id,
            EmailVerification.code == body.code,
            EmailVerification.used == False,
            EmailVerification.purpose == "change_email",
        )
    )
    ev = result.scalar_one_or_none()
    if not ev or ev.expires_at < _utcnow():
        raise HTTPException(status_code=400, detail="Invalid or expired code")

    ev.used = True
    current_user.email = current_user.pending_email
    current_user.pending_email = None
    current_user.is_email_verified = True
    await db.commit()
    return {"message": "Email updated successfully"}


# ── Sessions ───────────────────────────────────────────────────────────────────

@router.get("/sessions")
async def list_sessions(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.user_id == current_user.id,
            RefreshToken.revoked == False,
        )
    )
    sessions = result.scalars().all()
    return [
        {
            "id": s.id,
            "userAgent": s.user_agent,
            "createdAt": s.created_at.isoformat() if s.created_at else None,
            "expiresAt": s.expires_at.isoformat(),
        }
        for s in sessions
    ]


@router.delete("/sessions/{session_id}")
async def revoke_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.id == session_id,
            RefreshToken.user_id == current_user.id,
        )
    )
    rt = result.scalar_one_or_none()
    if not rt:
        raise HTTPException(status_code=404, detail="Session not found")
    rt.revoked = True
    await db.commit()
    return {"message": "Session revoked"}


# ── Delete account ─────────────────────────────────────────────────────────────

class DeleteAccountRequest(BaseModel):
    password: str | None = None


@router.delete("")
async def delete_account(
    body: DeleteAccountRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if current_user.password_hash:
        if not body.password or not pwd_ctx.verify(body.password, current_user.password_hash):
            raise HTTPException(status_code=400, detail="Correct password required to delete account")
    current_user.is_active = False
    await db.commit()
    return {"message": "Account deleted"}
