"""The provider inside a real Hermes: registration, streaming without a core patch, catalog, errors, approvals.

Needs a Hermes checkout on PYTHONPATH; no Vibe, no network.
"""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ["HERMES_HOME"])
ROWS = [
    {"id": "mistral-large-4-0", "label": "Mistral Large 4", "note": "Flagship", "config": {
        "thinking_levels": ["low", "medium", "high"], "supports_images": True, "max_context_length": 1048576,
        "auto_compact_threshold": 400000}},
    {"id": "mistral-medium-latest", "label": "Medium", "config": {
        "thinking_levels": ["off", "high"], "supports_images": False, "max_context_length": 262144,
        "auto_compact_threshold": None}},
]


def fake_vibe(directory, payload, code=0):
    """A ``vibe-acp`` with a Python beside it that answers the catalog bridge with ``payload``."""
    folder = Path(directory)
    (folder / "vibe-acp").write_text("#!/bin/sh\n")
    python = folder / "python"
    python.write_text(f"#!/bin/sh\nenv > '{folder}/env'\ncat <<'EOF'\n{json.dumps(payload)}\nEOF\nexit {code}\n")
    for path in (python, folder / "vibe-acp"):
        path.chmod(0o755)
    return str(folder / "vibe-acp")


class ProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = HOME / "plugins" / "model-providers" / "vibe-acp"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(ROOT)
        from providers import get_provider_profile
        cls.profile = get_provider_profile("vibe-acp")
        cls.module = sys.modules[type(cls.profile).__module__]

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name
        patcher = mock.patch.dict(os.environ, {"VIBE_ACP_BIN": fake_vibe(self.dir, {"ok": True, "models": ROWS}),
                                               "MISTRAL_API_KEY": "leak", "MISTRAL_VIBE_API_KEY": "leak"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.profile.invalidate_catalog_cache()

    def test_hermes_loads_it(self):
        self.assertIsNotNone(self.profile)
        self.assertEqual((self.profile.name, self.profile.auth_type), ("vibe-acp", "external_process"))

    def test_hermes_streams_it(self):
        from agent.turn_api_call import _should_stream
        agent = types.SimpleNamespace(provider="vibe-acp", base_url=self.profile.base_url, _disable_streaming=False,
                                      _has_stream_consumers=lambda: True)
        self.assertTrue(_should_stream(agent))
        self.assertFalse(self.profile.base_url.startswith("acp"))  # an unpatched Hermes never streams acp://

    def test_client_can_be_cancelled_by_hermes(self):
        client = self.profile.create_client(api_key="x", base_url=self.profile.base_url)
        self.addCleanup(client.close)
        self.assertTrue(callable(getattr(type(client), "cancel", None)))

    def test_catalog_feeds_picker_window_vision_and_levels(self):
        rows = self.profile.discover_models()
        self.assertEqual([(row["id"], row["label"]) for row in rows],
                         [("mistral-large-4-0", "Mistral Large 4"), ("mistral-medium-latest", "Medium")])
        self.assertEqual(self.profile.picker_catalog(True), ["mistral-large-4-0", "mistral-medium-latest"])
        # Vibe shortens a conversation at its own threshold; Hermes has to do it first.
        self.assertEqual(self.profile.get_model_context_length("mistral-large-4-0"), 400000)
        self.assertEqual(self.profile.get_model_context_length("mistral-medium-latest"), 262144)
        from agent.models_dev import get_model_capabilities
        large = get_model_capabilities("vibe-acp", "mistral-large-4-0", allow_network=False)
        medium = get_model_capabilities("vibe-acp", "mistral-medium-latest", allow_network=False)
        self.assertEqual((large.supports_vision, large.supports_tools, large.context_window), (True, True, 400000))
        self.assertFalse(medium.supports_vision)
        self.assertEqual(self.profile.supported_reasoning_efforts("mistral-medium-latest"), ("none", "high"))
        self.assertEqual(self.profile.setup_reasoning_efforts("mistral-large-4-0"), ("low", "medium", "high"))
        self.assertIsNone(self.profile.supported_reasoning_efforts("unknown"))

    def test_window_is_known_on_the_very_first_start(self):
        self.module.catalog._use([])
        self.assertEqual(self.profile.get_model_context_length("mistral-large-4-0"), 400000)

    def test_an_outage_is_not_asked_again_at_once(self):
        os.environ["VIBE_ACP_BIN"] = fake_vibe(self.dir, {"ok": False}, 1)
        self.module.catalog._use([])
        with mock.patch.object(self.module.catalog, "saved_rows", return_value=[]), \
                mock.patch.object(self.module.catalog, "_ask_vibe", side_effect=RuntimeError("down")) as ask:
            for _ in range(3):
                self.assertIsNone(self.profile.get_model_context_length("mistral-large-4-0"))
        self.assertEqual(ask.call_count, 1)

    def test_no_key_reaches_the_bridge(self):
        self.profile.discover_models()
        self.assertNotIn("leak", Path(self.dir, "env").read_text())

    def test_last_catalog_survives_an_outage_and_a_restart(self):
        self.profile.discover_models()
        os.environ["VIBE_ACP_BIN"] = fake_vibe(self.dir, {"ok": False, "error": "Timeout"}, 1)
        self.profile.invalidate_catalog_cache()
        self.assertEqual([row["id"] for row in self.profile.discover_models()], [row["id"] for row in ROWS])
        self.assertEqual([row["id"] for row in self.module.catalog.saved_rows()], [row["id"] for row in ROWS])

    def test_reasoning_level_is_passed_on(self):
        extras = self.profile.build_api_kwargs_extras
        self.assertEqual(extras(reasoning_config={"enabled": True, "effort": "high"}), ({}, {"reasoning_effort": "high"}))
        self.assertEqual(extras(reasoning_config={"enabled": False}), ({}, {"reasoning_effort": "off"}))
        self.assertEqual(extras(reasoning_config=None), ({}, {}))

    def test_hermes_switches_provider_on_a_spent_allowance(self):
        from agent.error_classifier import FailoverReason, classify_api_error
        error = sys.modules[f"{self.module.__name__}.errors"].VibeError(
            "You're out of Vibe allowance. It resets on January 1, 2027.", code=-31001, data={"reason": "usage_limit"})
        verdict = classify_api_error(error, provider="vibe-acp", model="mistral-5-0-flash")
        self.assertEqual((verdict.reason, verdict.retryable, verdict.should_fallback), (FailoverReason.billing, False, True))

    def test_budget_shows_up_in_usage(self):
        os.environ["VIBE_ACP_BIN"] = fake_vibe(self.dir, {"ok": True, "usage": {
            "plan": "Pro", "used_percent": 19.87, "reset_at": "2027-01-01T00:00:00Z", "payg_enabled": False}})
        usage = self.profile.fetch_account_usage()
        self.assertEqual((usage.plan, usage.windows[0].used_percent, usage.windows[0].reset_at.year), ("Pro", 19.87, 2027))
        self.assertEqual(usage.details, ())
        from agent.account_usage import declared_account_usage_policy
        self.assertIsNone(declared_account_usage_policy("vibe-acp"))  # the app's ordinary chip, as for ChatGPT

    def test_nothing_of_the_old_approval_shortcut_is_left(self):
        source = "".join(path.read_text() for path in ROOT.glob("*.py"))
        for name in ("_is_readonly_command", "VIBE_ACP_APPROVAL", "request_tool_approval"):
            self.assertNotIn(name, source)


if __name__ == "__main__":
    unittest.main()
