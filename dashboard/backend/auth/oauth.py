"""Google OAuth 2.0 helpers."""
from __future__ import annotations

import os
from urllib.parse import urlencode

import httpx


def _google_client_id() -> str:
    return os.getenv("GOOGLE_CLIENT_ID", "")

def _google_client_secret() -> str:
    return os.getenv("GOOGLE_CLIENT_SECRET", "")

def _backend_url() -> str:
    return os.getenv("BACKEND_URL", "http://localhost:8765")

def _frontend_url() -> str:
    return os.getenv("FRONTEND_URL", "http://localhost:5173")


def google_configured() -> bool:
    return bool(_google_client_id() and _google_client_secret())


def google_auth_url(state: str) -> str:
    params = {
        "client_id": _google_client_id(),
        "redirect_uri": f"{_backend_url()}/auth/google/callback",
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
    }
    return "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)


async def google_exchange_code(code: str) -> dict:
    """Exchange authorization code for user info."""
    async with httpx.AsyncClient() as client:
        token_resp = await client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": _google_client_id(),
                "client_secret": _google_client_secret(),
                "redirect_uri": f"{_backend_url()}/auth/google/callback",
                "grant_type": "authorization_code",
            },
        )
        token_resp.raise_for_status()
        access_token = token_resp.json()["access_token"]

        info_resp = await client.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        info_resp.raise_for_status()
        return info_resp.json()
