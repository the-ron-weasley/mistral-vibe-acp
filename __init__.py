"""Hermes model provider ``vibe-acp``: Mistral models through Mistral's own Vibe agent, over ACP.

One Hermes model call is one Vibe turn with one model call. Hermes keeps its agent loop, its tools, its approvals
(``approvals.mode``, Smart Approvals included) and its compaction; Vibe signs in and calls Mistral. See README.md.

Built on RaphaelRibes/mistral-vibe-acp 0.3.1 (MIT).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from . import account, catalog
from .client import VibeACPClient, launcher
from .environment import child_env
from .errors import classify_api_error
from .protocol import effort_from

#: Until Vibe answered once (its catalog of 2026-12-30).
_FIRST_MODELS = ("mistral-large-4-0", "mistral-5-0-flash", "mistral-5-0-nano", "mistral-medium-latest", "zai-glm-5-3",
                 "zai-glm-5-3-flash", "deepseek-v4-1-flash-1017")
#: Not ``acp://``: Hermes never streams such a route.
_BASE_URL = "process://vibe-acp"


class VibeACPProfile(ProviderProfile):
    def create_client(self, **client_kwargs: Any) -> Any:
        client_kwargs["command"] = launcher()
        client_kwargs["args"] = None
        return VibeACPClient(**client_kwargs)

    def build_api_kwargs_extras(self, *, reasoning_config: dict | None = None,
                                **context: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(reasoning_config, dict):
            return {}, {}
        effort = "off" if reasoning_config.get("enabled") is False else effort_from(reasoning_config)
        return {}, ({"reasoning_effort": effort} if effort else {})

    # -- models ------------------------------------------------------------------------

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        return [{key: row[key] for key in ("id", "label", "note") if row.get(key)} for row in catalog.rows()] or None

    def fetch_models(self, **kwargs: Any) -> list[str] | None:
        return [row["id"] for row in catalog.rows()] or None

    def invalidate_catalog_cache(self) -> None:
        catalog.forget()

    def get_model_context_length(self, model: str) -> int | None:
        if not catalog.capabilities:
            catalog.rows()  # the very first start: nothing on disk yet
        return catalog.capabilities.get(model, {}).get("context_window")

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        known = catalog.capabilities.get(model or "")
        return tuple(known["reasoning_efforts"]) if known else None

    # -- account -----------------------------------------------------------------------

    def setup_status(self, **kwargs: Any) -> dict[str, Any]:
        """Ask Vibe whether an account is signed in (no session, no model call)."""
        status = {"available": True, "logged_in": False, "plan": None, "login_command": [launcher(), "login"]}
        client = self.create_client()
        try:
            status["logged_in"] = client.sign_in_status()
            status["detail"] = "Signed in to Mistral" if status["logged_in"] else "Not signed in to Mistral"
        except Exception as exc:
            status["detail"] = str(exc)
            status["available"] = "not found" not in str(exc) and "Could not start" not in str(exc)
        finally:
            client.close()
        return status

    def external_auth_evidence(self) -> tuple[bool, str | None]:
        known = account.last_known(self.setup_status)
        return bool(known), "Vibe sign-in" if known else None

    def login_env(self) -> dict[str, str]:
        env = child_env()
        return {name: env[name] for name in ("VIBE_HOME", "HERMES_VIBE_ACP_BIN") if name in env}

    def missing_credentials_hint(self) -> str:
        return VibeACPClient.auth_required_hint

    def missing_command_hint(self) -> str:
        return VibeACPClient.missing_command_hint

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None) -> Any:
        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

        budget = catalog.usage()
        used = (budget or {}).get("used_percent")
        if not isinstance(used, (int, float)) or not math.isfinite(used) or used < 0:
            return None
        try:
            reset_at = datetime.fromisoformat(str(budget.get("reset_at")))
            reset_at = reset_at if reset_at.tzinfo else reset_at.replace(tzinfo=UTC)
        except ValueError:
            reset_at = None
        return AccountUsageSnapshot(
            provider=self.name, source="vibe_billing_api", fetched_at=datetime.now(UTC), title="Vibe plan usage",
            plan=str(budget.get("plan") or "")[:120] or None,
            windows=(AccountUsageWindow(label="Monthly Vibe budget", used_percent=float(used), reset_at=reset_at),),
            details=("Pay-as-you-go is on: usage past 100% is billed.",) if budget.get("payg_enabled") else ())

    def account_usage_policy(self) -> dict[str, Any]:
        return {"fetch_mode": "on_demand", "display_mode": "persistent", "precision": 1, "warn_used_percent": 80.0,
                "danger_used_percent": 95.0, "show_in_status": True, "show_unavailable": True,
                "summary_label": "Vibe monthly budget"}


def _setup_levels(model: str) -> tuple[str, ...] | None:
    known = catalog.capabilities.get(model)
    return tuple(level for level in known["reasoning_efforts"] if level != "none") if known else None


_known = catalog.load_saved()
profile = VibeACPProfile(
    name="vibe-acp",
    display_name="Mistral Vibe (ACP)",
    description="Mistral models through your signed-in Vibe; Hermes runs the tools. Coverage by the Vibe plan is "
                "Mistral's decision.",
    auth_type="external_process",
    base_url=_BASE_URL,
    env_vars=(),
    process_command=launcher(),
    process_args=(),
    login_args=("login",),
    supports_streaming=True,
    supports_health_check=False,
    fallback_models=tuple(_known) or _FIRST_MODELS,
    model_aliases={"large": "mistral-large-4-0", "flash": "mistral-5-0-flash", "nano": "mistral-5-0-nano",
                   "glm": "zai-glm-5-3", "glm-flash": "zai-glm-5-3-flash", "deepseek": "deepseek-v4-1-flash-1017"},
    model_capabilities=catalog.capabilities,
    # Vibe has no structured output over ACP: Hermes then asks for it in the prompt instead.
    unsupported_response_formats=("json_object", "json_schema"),
    classify_api_error=classify_api_error,
    setup_reasoning_efforts=_setup_levels,
    picker_catalog=lambda refresh=False: [row["id"] for row in catalog.rows(refresh=refresh)] or None,
)
register_provider(profile)
