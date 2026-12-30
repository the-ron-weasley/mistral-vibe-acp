"""Read Vibe's native model catalog and monthly plan budget.

This module runs inside the Mistral Vibe Python environment, not Hermes'. It
uses Vibe's own public catalog/billing clients and model usability rules so
Hermes does not offer embedding, audio, non-tool, unknown-plan, or third-party
models. ``--usage`` reads only the subscription and budget endpoints.

The command prints JSON only. Credentials are resolved by Vibe and are never
printed. Only Mistral's public HTTPS API is allowed for this first version;
custom/self-hosted endpoints retain the caller's static fallback.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def _model_payload(entry: Any) -> dict[str, Any] | None:
    """Indirection kept separate for offline contract tests."""
    from vibe.core.config.layers.model_catalog import _catalog_model_payload

    return _catalog_model_payload(entry)


def catalog_rows(catalog: Any) -> list[dict[str, str]]:
    """Convert a Vibe catalog to Hermes rows using Vibe's own accept rules."""
    return [
        {"id": row["id"], "label": row["label"], **({"note": row["note"]} if row.get("note") else {})}
        for row in catalog_configs(catalog)
    ]


def catalog_configs(catalog: Any) -> list[dict[str, Any]]:
    """Return picker rows plus the complete Vibe config for ACP injection."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in getattr(catalog, "models", []) if catalog is not None else []:
        model_id = str(getattr(entry, "id", "") or "").strip()
        if not model_id or model_id in seen:
            continue
        capabilities = getattr(entry, "capabilities", None)
        if not bool(getattr(capabilities, "completion_chat", False)):
            continue
        payload = _model_payload(entry)
        if payload is None:
            continue
        seen.add(model_id)
        row: dict[str, Any] = {
            "id": model_id,
            "label": str(getattr(entry, "label", None) or model_id),
            "config": payload,
        }
        description = getattr(entry, "description", None)
        if description:
            row["note"] = str(description)
        rows.append(row)
    return rows


def _public_mistral_https(api_base: str) -> bool:
    try:
        parts = urlsplit(api_base.strip())
    except ValueError:
        return False
    host = (parts.hostname or "").rstrip(".").lower()
    return (
        parts.scheme == "https"
        and bool(host)
        and (host == "mistral.ai" or host.endswith(".mistral.ai"))
        and parts.username is None
        and parts.password is None
    )


def _configured_provider() -> tuple[Any, Any]:
    """Read the existing Vibe user config and resolve its declared credential."""
    from vibe.core.config import load_dotenv_values
    from vibe.core.config.models import ProviderConfig
    from vibe.core.config.vibe_schema import DEFAULT_PROVIDERS
    from vibe.core.platform_auth._mistral import default_platform_credentials

    vibe_home = Path(os.environ.get("VIBE_HOME", "").strip() or (Path.home() / ".vibe"))
    # Match vibe-acp startup: explicit process values win, then VIBE_HOME/.env.
    load_dotenv_values(vibe_home / ".env")
    try:
        with (vibe_home / "config.toml").open("rb") as handle:
            raw = tomllib.load(handle)
    except FileNotFoundError:  # a first sign-in leaves none; Vibe then uses its defaults
        raw = {}
    providers = raw.get("providers", DEFAULT_PROVIDERS)
    if not isinstance(providers, list):
        raise RuntimeError("Vibe config has no providers list")
    provider_raw = next(
        (item for item in providers
         if (item.get("name") if isinstance(item, dict) else getattr(item, "name", None)) == "mistral"),
        None,
    )
    if provider_raw is None:
        raise RuntimeError("Vibe config has no Mistral provider")
    provider = ProviderConfig.model_validate(provider_raw)
    if not _public_mistral_https(provider.api_base):
        raise RuntimeError("Live catalog is restricted to Mistral's public HTTPS API")
    if provider.uses_credential_command:
        raise RuntimeError("credential_command catalog auth is not supported by this bridge")
    credentials = default_platform_credentials(
        provider.api_key_env_var or "MISTRAL_API_KEY",
        entrypoint="hermes-acp-catalog",
    )
    if hasattr(credentials, "has_credential") and not credentials.has_credential():
        raise RuntimeError("Vibe credential is unavailable")
    return provider, credentials


async def fetch_rows() -> list[dict[str, Any]]:
    from vibe.core.model_catalog.client import fetch_model_catalog

    provider, credentials = _configured_provider()
    catalog = await fetch_model_catalog(provider.api_base, credentials)
    if catalog is None:
        raise RuntimeError("Vibe model catalog is unavailable")
    return catalog_configs(catalog)


def usage_config(reads: Any) -> dict[str, Any] | None:
    """Normalize Vibe's billing read without exposing account identifiers."""
    detail = reads.budget.vibe_budget if reads.budget else None
    if detail is None or detail.initial_budget <= 0:
        return None
    subscription = reads.subscription
    payg = detail.payg_enabled
    if payg is None and subscription is not None:
        payg = subscription.vibe_payg_enabled
    plan = str(subscription.plan_name).strip() if subscription is not None else ""
    return {
        "plan": plan or None,
        "used_percent": float(detail.usage_percentage),
        "reset_at": detail.reset_at,
        "payg_enabled": bool(payg),
    }


async def fetch_usage() -> dict[str, Any] | None:
    from vibe.app_server._billing import HttpBillingGateway

    provider, credentials = _configured_provider()
    reads = await HttpBillingGateway().read(
        api_base=provider.api_base, credentials=credentials, with_budget=True,
    )
    return usage_config(reads)


def main() -> int:
    try:
        if sys.argv[1:] == ["--usage"]:
            print(json.dumps({"ok": True, "usage": asyncio.run(fetch_usage())}, ensure_ascii=False))
            return 0
        if sys.argv[1:]:
            raise ValueError("unknown bridge arguments")
        rows = asyncio.run(fetch_rows())
    except Exception as exc:
        # Deliberately no traceback, exception text or response body: URLs and
        # SDK messages can contain data a picker subprocess must not disclose.
        print(json.dumps({"ok": False, "error": type(exc).__name__}))
        return 1
    print(json.dumps({"ok": True, "models": rows}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
