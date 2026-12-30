"""Vibe's own model catalog and plan budget, without a session and without a model call.

``vibe_catalog.py`` runs in Vibe's Python and asks Vibe's own clients, with Vibe's own login. The last good
catalog is kept on disk: Hermes reads the context window and the image support of a model when it loads the
plugin, before anyone opened a model picker. It holds model names and limits only.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .environment import child_env, vibe_binary

logger = logging.getLogger(__name__)
_FRESH_SECONDS = 300.0
_RETRY_SECONDS = 30.0
_LEVEL_NAMES = {"off": "none"}  # Vibe's word, Hermes' word

_lock = threading.Lock()
_rows: list[dict[str, Any]] = []
_read_at: float | None = None
#: Hermes keeps a reference to this mapping (``ProviderProfile.model_capabilities``): changed in place only.
capabilities: dict[str, dict[str, Any]] = {}


def _ask_vibe(*args: str, timeout: float) -> dict[str, Any]:
    env = child_env()
    binary = vibe_binary(env)
    python = binary.parent / "python" if binary else None
    if python is None or not python.is_file():
        raise RuntimeError("vibe-acp was not found; set HERMES_VIBE_ACP_BIN to its path")
    done = subprocess.run([str(python), str(Path(__file__).with_name("vibe_catalog.py")), *args],
                          capture_output=True, text=True, timeout=timeout, env=env, check=False)
    try:
        answer = json.loads(done.stdout)
    except ValueError:
        raise RuntimeError(f"Vibe's catalog reader failed (exit {done.returncode})") from None
    if not isinstance(answer, dict) or answer.get("ok") is not True:
        raise RuntimeError(f"Vibe's catalog reader failed: {str(answer)[:200]}")
    return answer


def _file() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "plugin-data" / "vibe-acp" / "catalog.json"


def saved_rows() -> list[dict[str, Any]]:
    try:
        rows = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError, ImportError):
        return []
    return [row for row in rows if isinstance(row, dict) and row.get("id")] if isinstance(rows, list) else []


def _save(rows: list[dict[str, Any]]) -> None:
    try:
        path = _file()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        draft = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}")
        draft.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        draft.replace(path)
    except OSError as exc:
        logger.debug("vibe-acp: catalog not saved: %s", exc)


def _use(rows: list[dict[str, Any]]) -> None:
    global _rows
    _rows = rows
    described = {}
    for row in rows:
        config = row.get("config") or {}
        levels = config.get("thinking_levels") or []
        # Vibe shortens a conversation by itself at its own threshold. Hermes has to see that limit, or Vibe
        # would rewrite the transcript before Hermes compacts it.
        limits = [value for value in (config.get("max_context_length"), config.get("auto_compact_threshold"))
                  if isinstance(value, int) and value > 0]
        described[row["id"]] = {
            "supports_tools": True, "supports_vision": bool(config.get("supports_images")),
            "supports_reasoning": bool(levels),
            "reasoning_efforts": [_LEVEL_NAMES.get(level, level) for level in levels],
            **({"context_window": min(limits)} if limits else {})}
    capabilities.update(described)
    for gone in capabilities.keys() - described.keys():
        del capabilities[gone]


def rows(*, refresh: bool = False) -> list[dict[str, Any]]:
    """The account's models; the last known ones when Vibe does not answer."""
    global _read_at
    with _lock:
        if not refresh and _read_at is not None and time.monotonic() - _read_at < _FRESH_SECONDS:
            return list(_rows)
        try:
            found = [row for row in _ask_vibe(timeout=20.0).get("models") or [] if isinstance(row, dict) and row.get("id")]
            if not found:
                raise RuntimeError("Vibe listed no models")
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            logger.info("vibe-acp: using the last known models: %s", exc)
            if not _rows:
                _use(saved_rows())
            _read_at = time.monotonic() - _FRESH_SECONDS + _RETRY_SECONDS
            return list(_rows)
        _use(found)
        _save(found)
        _read_at = time.monotonic()
        return list(_rows)


def forget() -> None:
    global _read_at
    _read_at = None


def load_saved() -> list[str]:
    """Fill ``capabilities`` from disk, when Hermes loads the plugin."""
    _use(saved_rows())
    return [row["id"] for row in _rows]


def usage() -> dict[str, Any] | None:
    return _ask_vibe("--usage", timeout=10.0).get("usage")
