"""The environment of every process this plugin starts. Standard library only: ``login.py`` uses it too."""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

#: The only variables handed over. Anything else, provider keys and bot tokens included, stays in Hermes.
ALLOWED = frozenset({
    # Who and where the user is, and how the CLI is found.
    "HOME", "USER", "LOGNAME", "SHELL", "PATH", "TERM", "TMPDIR", "TEMP", "TMP", "TZ",
    "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LC_COLLATE", "LC_NUMERIC", "LC_TIME", "LC_MONETARY",
    # Vibe's own folder and the CLI chosen by the user.
    "VIBE_HOME", "HERMES_VIBE_ACP_BIN",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME",
    # Vibe keeps its login in the desktop keyring, reached over the session bus.
    "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "XDG_CURRENT_DESKTOP",
    # Reaching Mistral from behind a proxy or a private certificate authority.
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
})
SAVE_DIR = "VIBE_SESSION_LOGGING__SAVE_DIR"
#: Older than any running turn (``HERMES_VIBE_ACP_MAX``), so nothing live is ever swept.
_ABANDONED_SECONDS = 86400


def setting(name: str) -> str:
    """One setting of the active Hermes profile: its ``.env``, then the process environment.

    A gateway serving several profiles does not load their ``.env`` into its own environment, so reading
    ``os.environ`` alone would run one profile on another profile's Mistral login.
    """
    try:
        from agent.secret_scope import UnscopedSecretError
        from hermes_cli.config import get_env_value_prefer_dotenv
    except ImportError:  # tests, login.py
        return (os.environ.get(name) or "").strip()
    try:
        return (get_env_value_prefer_dotenv(name) or "").strip()
    except UnscopedSecretError:
        return ""


def child_env() -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if name in ALLOWED}
    # VIBE_ACP_BIN is the name this provider used before 1.0.
    for name, value in (("VIBE_HOME", setting("VIBE_HOME")),
                        ("HERMES_VIBE_ACP_BIN", setting("HERMES_VIBE_ACP_BIN") or setting("VIBE_ACP_BIN"))):
        env.pop(name, None)
        if value:
            env[name] = value
    return env


def vibe_binary(env: dict[str, str]) -> Path | None:
    """The ``vibe-acp`` the launcher will start, or None."""
    for name in (env.get("HERMES_VIBE_ACP_BIN"), "vibe-acp", os.path.join(env.get("HOME") or "", ".local/bin/vibe-acp")):
        if name and (found := shutil.which(name, path=env.get("PATH"))):
            return Path(found).resolve()
    return None


def session_store(env: dict[str, str]) -> Path:
    """Where Vibe keeps the sessions of this plugin, apart from the user's own.

    One stable folder: its path is part of Vibe's system prompt, so a new one per process would miss
    Mistral's prompt cache. Each session is deleted after its turn.
    """
    return Path(env.get("VIBE_HOME") or Path(env.get("HOME") or Path.home()) / ".vibe") / "hermes-sessions"


def remove_session(store: Path, session_id: str) -> None:
    """Remove one conversation whose Vibe process is gone and can no longer delete it."""
    if re.fullmatch(r"[0-9A-Za-z-]{8,64}", session_id):
        for folder in (store / "unified" / session_id, store / "plugins" / "data" / session_id):
            shutil.rmtree(folder, ignore_errors=True)


def sweep_sessions(store: Path) -> None:
    """Remove conversations left behind by a Vibe process that was killed in the middle of a turn."""
    cutoff = time.time() - _ABANDONED_SECONDS
    for folder in (store / "unified", store / "plugins" / "data"):
        try:
            entries = [entry for entry in folder.iterdir() if entry.is_dir() and not entry.is_symlink()]
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                continue
