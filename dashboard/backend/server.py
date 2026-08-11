"""
PolyView Dashboard Backend — FastAPI + SSE

Endpoints:
  GET /api/bots              -> list all active/recently-active bots
  GET /api/bots/{id}/state   -> current JSON state for one bot
  GET /api/bots/{id}/history -> last 7 days of {ts, balance} history
  GET /api/bots/{id}/trades  -> last 500 closed trade records
  GET /events                -> SSE stream (state_update every ~1s, heartbeat every 30s)
  POST /auth/*               -> authentication endpoints
  GET/PUT/DELETE /account/*  -> account management endpoints
  GET /                      -> serve React frontend (dist/) in production

Run:
  pip install -r requirements.txt
  uvicorn dashboard.backend.server:app --host 0.0.0.0 --port 8765 --reload
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from dashboard.backend.account.router import router as account_router
from dashboard.backend.auth.router import router as auth_router
from dashboard.backend.database import init_db
from dashboard.backend.state_manager import load_history, load_trades, scan_active_bots

# ── Paths ──────────────────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_STATE_DIR = _REPO_ROOT / "dashboard" / "state"
_DIST_DIR = _REPO_ROOT / "dashboard" / "frontend" / "dist"

FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(title="PolyView", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

app.include_router(auth_router)
app.include_router(account_router)


# ── API routes ─────────────────────────────────────────────────────────────────

@app.get("/api/bots")
async def list_bots():
    return scan_active_bots(_STATE_DIR)


@app.get("/api/bots/{bot_id}/state")
async def bot_state(bot_id: str):
    state_file = _STATE_DIR / f"{bot_id}.json"
    if not state_file.exists():
        raise HTTPException(status_code=404, detail=f"Bot {bot_id!r} not found")
    try:
        return json.loads(state_file.read_text("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/bots/{bot_id}/history")
async def bot_history(bot_id: str):
    return load_history(_STATE_DIR, bot_id)


@app.get("/api/bots/{bot_id}/trades")
async def bot_trades(bot_id: str):
    return load_trades(_STATE_DIR, bot_id)


# ── SSE stream ────────────────────────────────────────────────────────────────

async def _sse_generator() -> AsyncGenerator[dict, None]:
    last_heartbeat = time.time()
    try:
        while True:
            now = time.time()
            bots = scan_active_bots(_STATE_DIR)
            yield {
                "event": "state_update",
                "data": json.dumps(bots),
            }
            if now - last_heartbeat >= 30.0:
                yield {"event": "heartbeat", "data": json.dumps({"ts": now})}
                last_heartbeat = now
            await asyncio.sleep(1.0)
    except asyncio.CancelledError:
        pass


@app.get("/events")
async def sse_stream():
    return EventSourceResponse(_sse_generator())


# ── Static frontend (production build) ────────────────────────────────────────

if _DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=_DIST_DIR / "assets"), name="assets")

    @app.get("/")
    async def serve_index():
        index = _DIST_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return {"status": "frontend not built — run: cd dashboard/frontend && npm run build"}

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        """Catch-all: serve index.html for SPA client-side routing."""
        index = _DIST_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        raise HTTPException(status_code=404)

else:
    @app.get("/")
    async def dev_redirect():
        return {"status": "dev mode — frontend at http://localhost:5173", "api": "/api/bots"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("dashboard.backend.server:app", host="0.0.0.0", port=8765, reload=True)
