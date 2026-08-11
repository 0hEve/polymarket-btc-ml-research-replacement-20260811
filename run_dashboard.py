#!/usr/bin/env python3
"""
PolyView Dashboard Launcher
Starts FastAPI backend and React frontend with one command.
"""

import secrets
import subprocess
import sys
import time
import os
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "dashboard" / "backend"
FRONTEND_DIR = ROOT / "dashboard" / "frontend"
STATE_DIR = ROOT / "dashboard" / "state"
ENV_FILE = ROOT / "dashboard" / ".env"

FRONTEND_HOST = "127.0.0.1"
FRONTEND_PORT = 5173
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8765
FRONTEND_URL = f"http://localhost:{FRONTEND_PORT}"
BACKEND_URL = f"http://localhost:{BACKEND_PORT}"


def check_command_exists(cmd: str) -> bool:
    result = subprocess.run(
        ["where" if sys.platform == "win32" else "which", cmd],
        capture_output=True,
    )
    return result.returncode == 0


def load_env_file() -> dict:
    """Load key=value pairs from dashboard/.env if it exists."""
    env = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            # Strip surrounding quotes (single or double)
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            env[key] = val
    return env


def ensure_secret_key(env: dict) -> dict:
    """Generate and persist a SECRET_KEY if one is not already configured."""
    if not env.get("SECRET_KEY", "").strip() and not os.getenv("SECRET_KEY"):
        key = secrets.token_hex(32)
        env["SECRET_KEY"] = key

        lines = []
        if ENV_FILE.exists():
            lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
        lines.append(f"SECRET_KEY={key}")
        ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
        ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  Generated new SECRET_KEY -> saved to {ENV_FILE.relative_to(ROOT)}")

    return env


def build_subprocess_env(env_file: dict) -> dict:
    """Merge env file + caller env, injecting required auth vars."""
    env = os.environ.copy()
    # .env file values fill in anything not already in the OS environment
    for k, v in env_file.items():
        env.setdefault(k, v)
    env.setdefault("FRONTEND_URL", FRONTEND_URL)
    env.setdefault("BACKEND_URL", BACKEND_URL)
    return env


def print_config_summary(env: dict) -> None:
    """Print which optional services are configured."""
    def configured(key: str) -> bool:
        return bool(env.get(key, "").strip())

    google_ok = configured("GOOGLE_CLIENT_ID") and configured("GOOGLE_CLIENT_SECRET")
    smtp_ok = configured("SMTP_HOST") and configured("SMTP_USER") and configured("SMTP_PASS")

    print("  Optional services:")
    if google_ok:
        print(f"    Google OAuth : configured")
        print(f"      -> Ensure this redirect URI is in your Google Cloud Console:")
        print(f"         {BACKEND_URL}/auth/google/callback")
    else:
        print(f"    Google OAuth : NOT configured  <- add GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET to dashboard/.env")
    print(f"    Email (SMTP) : {'configured' if smtp_ok else 'dev mode (email verification skipped, accounts auto-verified)'}")


def install_backend_deps() -> bool:
    if not (BACKEND_DIR / "requirements.txt").exists():
        print("  requirements.txt not found")
        return False

    print("  Installing backend dependencies...")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
        cwd=BACKEND_DIR,
    )
    return result.returncode == 0


def install_frontend_deps() -> bool:
    if not (FRONTEND_DIR / "node_modules").exists():
        print("  Installing frontend dependencies...")
        try:
            npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
            result = subprocess.run(
                [npm_cmd, "install"],
                cwd=FRONTEND_DIR,
                capture_output=True,
                text=True,
                timeout=120,
                shell=sys.platform == "win32",
            )
            if result.returncode != 0:
                print(f"  npm install failed: {result.stderr}")
                print("\n  Node.js/npm not found. Please install from https://nodejs.org/")
                return False
        except FileNotFoundError:
            print("  npm not found in PATH")
            print("\n  Node.js/npm not installed. Please:")
            print("    1. Download from https://nodejs.org/ (LTS version)")
            print("    2. Run the installer")
            print("    3. Restart your terminal/PowerShell")
            return False
        except subprocess.TimeoutExpired:
            print("  npm install timed out (>2 minutes)")
            return False

    return True


def start_backend(env: dict) -> Optional[subprocess.Popen]:
    """Start FastAPI backend — output flows directly to terminal so errors are visible."""
    print("  Starting backend (FastAPI)...")
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "dashboard.backend.server:app",
             "--host", BACKEND_HOST, "--port", str(BACKEND_PORT)],
            cwd=ROOT,
            env=env,
            # No stdout/stderr capture — backend logs are visible directly in terminal
        )
        return proc
    except Exception as e:
        print(f"  Failed to start backend: {e}")
        return None


def start_frontend(env: dict) -> Optional[subprocess.Popen]:
    """Start React dev server."""
    print("  Starting frontend (React)...")
    try:
        npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
        proc = subprocess.Popen(
            [npm_cmd, "run", "dev"],
            cwd=FRONTEND_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=sys.platform == "win32",
            env=env,
        )
        return proc
    except Exception as e:
        print(f"  Failed to start frontend: {e}")
        return None


def main():
    print("=" * 60)
    print("  PolyView Dashboard Launcher")
    print("=" * 60)
    print()

    # Ensure state directory exists
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    # Load .env and ensure SECRET_KEY exists
    env_file = load_env_file()
    env_file = ensure_secret_key(env_file)
    subprocess_env = build_subprocess_env(env_file)

    print_config_summary(subprocess_env)
    print()

    # Check dependencies
    if not install_backend_deps():
        print("  Failed to install backend dependencies")
        sys.exit(1)

    if not install_frontend_deps():
        print("  Failed to install frontend dependencies")
        sys.exit(1)

    # Start services
    backend = start_backend(subprocess_env)
    if not backend:
        sys.exit(1)

    time.sleep(2)  # Give backend time to start

    frontend = start_frontend(subprocess_env)
    if not frontend:
        backend.terminate()
        sys.exit(1)

    print()
    print("=" * 60)
    print("  Dashboard is running!")
    print("=" * 60)
    print()
    print(f"  Frontend:  {FRONTEND_URL}")
    print(f"  Backend:   {BACKEND_URL}")
    print()
    print("  Auth:")
    print(f"    Register:  {FRONTEND_URL}/register")
    print(f"    Login:     {FRONTEND_URL}/login")
    print()
    print("  Admin setup:")
    print("    Copy dashboard/backend/admins.example.json to admins.json")
    print("    and replace the sample address with your admin email.")
    print()
    print("  Paper trader (separate terminal):")
    print("    python -m NN_Poly_bot.live.paper_trader")
    print()
    print("  Press Ctrl+C to stop all services")
    print("=" * 60)
    print()

    try:
        while True:
            if backend.poll() is not None:
                print("  Backend crashed. Stopping frontend...")
                frontend.terminate()
                break

            if frontend.poll() is not None:
                print("  Frontend crashed. Stopping backend...")
                backend.terminate()
                break

            time.sleep(1)

    except KeyboardInterrupt:
        print("\n\n  Shutting down...")
        backend.terminate()
        frontend.terminate()

        try:
            backend.wait(timeout=3)
            frontend.wait(timeout=3)
        except subprocess.TimeoutExpired:
            backend.kill()
            frontend.kill()

        print("  Shutdown complete")


if __name__ == "__main__":
    main()
