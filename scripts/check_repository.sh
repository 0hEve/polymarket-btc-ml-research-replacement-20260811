#!/usr/bin/env bash
set -euo pipefail

repository_root="$(git rev-parse --show-toplevel)"
cd "$repository_root"

blocked_paths="$({
  git ls-files
} | rg '(^|/)\.env$|(^|/)\.env\.(local|development|production|test)$|users\.db$|admins\.json$|(^|/)\.idea/|(^|/)\.claude/|__pycache__/|\.pyc$|(^|/)logs/' || true)"

if [[ -n "$blocked_paths" ]]; then
  echo "Blocked files are tracked:" >&2
  echo "$blocked_paths" >&2
  exit 1
fi

if command -v gitleaks >/dev/null 2>&1; then
  gitleaks git --redact=100 --no-banner
else
  echo "gitleaks not installed; skipping secret scan" >&2
fi

python3 -m compileall -q \
  NN_Poly_bot dashboard/backend legacy fetch.py logger.py run_dashboard.py

echo "Repository checks passed."
