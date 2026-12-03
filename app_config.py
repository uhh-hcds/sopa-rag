"""Central configuration for the UKE Premedication app.

Secrets live in ``.env`` at the project root (gitignored). Copy
``.env.example`` to ``.env`` and fill in real values. Real environment
variables always take precedence over values in ``.env``.

The loader is intentionally stdlib-only so it works with the core
requirements and on the GPU server without extra packages.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


def load_env_file(path: str | Path | None = None, *, override: bool = False) -> None:
    """Load ``KEY=VALUE`` pairs from a ``.env`` file into ``os.environ``.

    Supports blank lines, ``#`` comments, an optional ``export`` prefix, and
    single- or double-quoted values. Existing environment variables win unless
    ``override=True``.
    """
    env_path = Path(path) if path is not None else Path(
        os.environ.get("UKE_ENV_FILE", DEFAULT_ENV_FILE)
    )
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]

        if override or key not in os.environ:
            os.environ[key] = value


load_env_file()


def get_str(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def get_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def get_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _session_secret() -> str:
    value = get_str("SESSION_SECRET")
    if value:
        return value
    generated = secrets.token_urlsafe(48)
    print(
        "WARNING: SESSION_SECRET is not set. Generated an ephemeral key; "
        "sessions will not survive a restart. Add SESSION_SECRET to .env."
    )
    return generated


def _warn_if_placeholder(name: str, value: str) -> None:
    markers = ("replace-with-", "change-me", "changeme", "your-")
    if value and any(marker in value.lower() for marker in markers):
        print(f"WARNING: {name} still contains a placeholder. Edit .env before deploying.")


# --- Authentication / session ------------------------------------------------
SESSION_SECRET = _session_secret()
DEFAULT_ADMIN_USERNAME = get_str("DEFAULT_ADMIN_USERNAME", "Admin")
DEFAULT_ADMIN_PASSWORD = get_str("DEFAULT_ADMIN_PASSWORD")

_warn_if_placeholder("SESSION_SECRET", SESSION_SECRET)
_warn_if_placeholder("DEFAULT_ADMIN_PASSWORD", DEFAULT_ADMIN_PASSWORD)

# --- Storage -----------------------------------------------------------------
DB_FILE = get_str("UKE_DB_FILE", "uke_database.db")

# --- API credentials (optional; local model servers usually need none) ------
JUDGE_API_KEY = get_str("JUDGE_API_KEY")
MEDGEMMA_API_KEY = get_str("MEDGEMMA_API_KEY")
