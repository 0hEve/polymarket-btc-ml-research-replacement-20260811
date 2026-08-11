"""SMTP email helpers (verification codes + password reset links)."""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def _smtp_host() -> str:
    return os.getenv("SMTP_HOST", "")

def _smtp_port() -> int:
    return int(os.getenv("SMTP_PORT", "587"))

def _smtp_user() -> str:
    return os.getenv("SMTP_USER", "")

def _smtp_pass() -> str:
    return os.getenv("SMTP_PASS", "")

def _from_email() -> str:
    return os.getenv("FROM_EMAIL", "PolyView <noreply@polyview.app>")

def _frontend_url() -> str:
    return os.getenv("FRONTEND_URL", "http://localhost:5173")


def _smtp_configured() -> bool:
    return bool(_smtp_host() and _smtp_user() and _smtp_pass())


async def send_verification_code(to_email: str, code: str) -> None:
    subject = "Your PolyView verification code"
    html = f"""
    <div style="font-family:sans-serif;max-width:480px;margin:auto;padding:2rem">
      <h2 style="color:#D97757;margin:0 0 1rem">PolyView</h2>
      <p>Your email verification code is:</p>
      <div style="font-size:2rem;font-weight:700;letter-spacing:0.35em;color:#111;
                  padding:1.25rem;background:#f5f5f5;border-radius:8px;text-align:center">
        {code}
      </div>
      <p style="color:#666;font-size:0.85rem;margin-top:1rem">
        This code expires in 10&nbsp;minutes. If you didn't request this, ignore this email.
      </p>
    </div>
    """
    if _smtp_configured():
        await _send(to_email, subject, html)
    else:
        log.info("[DEV] Verification code for %s: %s", to_email, code)


async def send_password_reset(to_email: str, token: str) -> None:
    reset_url = f"{_frontend_url()}/reset-password?token={token}"
    subject = "Reset your PolyView password"
    html = f"""
    <div style="font-family:sans-serif;max-width:480px;margin:auto;padding:2rem">
      <h2 style="color:#D97757;margin:0 0 1rem">PolyView</h2>
      <p>Click the button below to reset your password. This link expires in 1&nbsp;hour.</p>
      <a href="{reset_url}"
         style="display:inline-block;padding:0.75rem 1.5rem;background:#D97757;
                color:#fff;border-radius:8px;text-decoration:none;font-weight:600;margin:1rem 0">
        Reset Password
      </a>
      <p style="color:#666;font-size:0.85rem">
        Or copy: <a href="{reset_url}" style="color:#D97757">{reset_url}</a>
      </p>
      <p style="color:#666;font-size:0.85rem">
        If you didn't request a reset, ignore this email.
      </p>
    </div>
    """
    if _smtp_configured():
        await _send(to_email, subject, html)
    else:
        log.info("[DEV] Password reset URL for %s: %s", to_email, reset_url)


async def _send(to_email: str, subject: str, html: str) -> None:
    import aiosmtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = _from_email()
    msg["To"] = to_email
    msg.attach(MIMEText(html, "html"))

    await aiosmtplib.send(
        msg,
        hostname=_smtp_host(),
        port=_smtp_port(),
        username=_smtp_user(),
        password=_smtp_pass(),
        start_tls=True,
        timeout=15,
    )
