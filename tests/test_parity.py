"""What this provider needs to match Hermes' other subscription providers: errors, models, images, stop, profiles.

Run with ``python -m unittest discover tests``; needs no Vibe and no network.
"""

import json
import os
import threading
import time
import unittest

import test_delivery as base
from test_delivery import TERMINAL, client, environment, errors

PNG = "data:image/png;base64,iVBORw0KGgo="


def picture(url=PNG):
    return {"type": "image_url", "image_url": {"url": url}}


class ParityTest(base.ClientTest):
    # The upstream cases run in test_delivery; only the helpers are wanted here.
    for _name in [name for name in dir(base.ClientTest) if name.startswith("test_")]:
        locals()[_name] = None

    def verdict(self, **error):
        with self.assertRaises(errors.VibeError) as caught:
            self.ask({"error": error})
        return errors.classify_api_error(caught.exception) or {}

    def shown(self, order=None, acp=None, content=None, **kwargs):
        text = json.dumps({"show": 1, **(order or {})})
        messages = kwargs.pop("messages", None) or [{"role": "user", "content": content(text) if content else text}]
        reply = (acp or self.acp("--models")).create(messages=messages, timeout=20, **kwargs)
        return json.loads(reply.choices[0].message.content)

    # -- errors ------------------------------------------------------------------------

    def test_spent_allowance_goes_to_the_fallback_without_a_retry(self):
        verdict = self.verdict(code=-31001, message="You're out of Vibe allowance. It resets on January 1, 2027.",
                               data={"reason": "usage_limit", "resetAt": "2027-01-01T00:00:00+00:00"})
        self.assertEqual((verdict["reason"], verdict["retryable"], verdict["should_fallback"]), ("billing", False, True))
        self.assertIn("January 1, 2027", verdict["error_context"]["display_message"])

    def test_each_vibe_error_gets_its_reason(self):
        status = "API error occurred: Status {}. Body: {{}}"
        for reason, error in [
            ("rate_limit", {"code": -31001, "message": "Rate limit exceeded for mistral (model: m)."}),
            ("auth", {"code": -32000, "message": "Invalid API key."}),
            ("auth", {"code": -31009, "message": "Credential unavailable."}),
            ("context_overflow", {"code": -31004, "message": "Context too long for mistral (model: m)."}),
            ("context_overflow", {"code": -32603, "message": "compaction summary and required continuation context "
                                                             "cannot fit the configured token threshold"}),
            ("content_policy_blocked", {"code": -31005, "message": "The model declined."}),
            ("model_entitlement", {"code": -31012, "message": "Upgrade."}),
            ("server_error", {"code": -32603, "message": status.format(500)}),
            ("overloaded", {"code": -32603, "message": status.format(503)}),
            ("model_not_found", {"code": -32603, "message": status.format(404)}),
            ("format_error", {"code": -32603, "message": status.format(400)}),
        ]:
            with self.subTest(reason, **error):
                self.assertEqual(self.verdict(**error).get("reason"), reason)

    def test_errors_of_others_are_left_to_hermes(self):
        self.assertIsNone(errors.classify_api_error(ValueError("x")))
        self.assertIsNone(errors.classify_api_error(errors.VibeError("something new", code=-32603)))

    def test_cut_answer_is_reported_as_length(self):
        for stream in (False, True):
            answer = self.ask({"reply": ["half"], "stop": "max_tokens"}, stream=stream)
            finish = ([c.choices[0].finish_reason for c in answer if c.choices][-1] if stream
                      else answer.choices[0].finish_reason)
            self.assertEqual(finish, "length")

    def test_missing_usage_is_unknown_not_zero(self):
        self.assertIsNone(self.ask({"reply": ["x"], "no_usage": 1}).usage)

    def test_a_model_stuck_on_vibes_own_tools_is_stopped(self):
        with self.assertRaises(errors.VibeError) as caught:
            self.ask({"native": 9}, tools=[TERMINAL])
        self.assertEqual(errors.classify_api_error(caught.exception)["reason"], "server_error")

    # -- model and thinking ------------------------------------------------------------

    def test_unknown_model_is_refused_not_replaced(self):
        with self.assertRaises(errors.VibeError) as caught:
            self.shown(model="claude-opus")
        self.assertEqual(errors.classify_api_error(caught.exception)["reason"], "model_not_found")
        self.assertIn("small", str(caught.exception))

    def test_thinking_uses_the_levels_of_the_chosen_model(self):
        for effort, level in [("medium", "medium"), ("none", "off"), ("xhigh", "medium"), ("ultra", "max")]:
            with self.subTest(effort):
                seen = self.shown(model="big", reasoning_effort=effort)
                self.assertEqual((seen["model"], seen["thinking"]), ("big", level))

    # -- images ------------------------------------------------------------------------

    def test_images_reach_vibe_and_are_named_in_the_text(self):
        seen = self.shown(content=lambda text: [picture(), {"type": "text", "text": text}])
        self.assertEqual([block["type"] for block in seen["prompt"]], ["text", "image"])
        self.assertEqual((seen["prompt"][1]["data"], seen["prompt"][1]["mimeType"]), ("iVBORw0KGgo=", "image/png"))
        self.assertIn("[Image 1", seen["prompt"][0]["text"])

    def test_image_from_a_tool_result_is_sent(self):
        seen = self.shown(messages=[
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "shot", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "done"}, picture()]},
            {"role": "user", "content": json.dumps({"show": 1})}])
        self.assertEqual(len(seen["prompt"]), 2)

    def test_only_the_last_eight_images_go_out_and_links_are_not_opened(self):
        seen = self.shown(content=lambda text: [picture("https://example.test/a.png"), *[picture()] * 10,
                                                {"type": "text", "text": text}])
        self.assertEqual(len(seen["prompt"]), 9)
        self.assertEqual(seen["prompt"][0]["text"].count("[Image not sent"), 3)

    def test_a_model_without_vision_gets_the_text(self):
        seen = self.shown({"no_images": 1}, content=lambda text: [picture(), {"type": "text", "text": text}])
        self.assertEqual(len(seen["prompt"]), 1)
        self.assertIn("[Image not sent", seen["prompt"][0]["text"])

    # -- stop, clean up, profiles ------------------------------------------------------

    def test_cancel_ends_a_hanging_call_at_once_and_is_not_retried(self):
        acp, caught = self.acp(), []

        def call():
            try:
                list(self.ask({"hang": 1}, acp, stream=True))
            except Exception as exc:
                caught.append(exc)

        thread = threading.Thread(target=call)
        thread.start()
        while not acp._active_processes:
            time.sleep(0.01)
        time.sleep(0.3)
        process, started = next(iter(acp._active_processes)), time.monotonic()
        acp.cancel()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - started, 2.5)
        self.assertIsNotNone(process.wait(3))
        self.assertEqual(errors.classify_api_error(caught[0])["reason"], "timeout")
        self.assertFalse(acp._active_processes)
        self.assertEqual(self.text({"reply": ["again"]}, acp), "again")

    def test_a_reported_error_keeps_the_process_and_deletes_the_session(self):
        acp = self.acp("--models")
        with self.assertRaises(errors.VibeError):
            self.ask({"error": {"code": -31001, "message": "Rate limit exceeded."}}, acp)
        self.assertEqual(len(client._POOL), 1)
        self.assertIn(["session/delete", None, None], self.shown(acp=acp)["log"])

    def test_vibe_compacts_as_late_as_the_model_allows(self):
        self.addCleanup(client.catalog._use, [])
        client.catalog._use([
            {"id": "large", "config": {"provider": "mistral", "max_context_length": 1048576, "auto_compact_threshold": 400000}},
            {"id": "tiny", "config": {"max_context_length": 40000}}, {"id": "unknown", "config": {}}])
        self.assertEqual(json.loads(self.shown()["env"]["VIBE_MODELS"]), {
            "large": {"name": "large", "provider": "mistral", "auto_compact_threshold": 1024576},
            "tiny": {"name": "tiny", "provider": "mistral", "auto_compact_threshold": 30000}})
        client.catalog._use([])
        self.assertNotIn("VIBE_MODELS", self.shown()["env"])  # a new limit needs a new process

    def test_a_new_sign_in_counts_at_once(self):
        login = self.dir / "login"
        acp = self.acp("--models", "--needs", str(login))
        self.assertFalse(acp.sign_in_status())
        with self.assertRaises(errors.VibeError):
            self.shown(acp=acp)
        login.touch()
        self.assertTrue(acp.sign_in_status())
        self.assertTrue(self.shown(acp=acp)["log"])

    def test_vibe_keeps_no_copy_of_the_conversation(self):
        acp = self.acp("--models")
        self.shown(acp=acp)
        self.assertIn(["session/delete", None, None], self.shown(acp=acp)["log"])

    def test_profiles_do_not_share_a_process(self):
        pids = []
        for home in ("one", "two"):
            os.environ["VIBE_HOME"] = str(self.dir / home)
            seen = self.shown()
            self.assertEqual(seen["env"]["VIBE_HOME"], str(self.dir / home))
            pids.append(seen["env"]["VIBE_SESSION_LOGGING__SAVE_DIR"])
        self.assertEqual(pids, [str(self.dir / home / "hermes-sessions") for home in ("one", "two")])
        self.assertEqual(len(client._POOL), 2)

    def test_side_calls_and_telemetry_are_off(self):
        env = self.shown()["env"]
        self.assertEqual((env["VIBE_SESSION_LOGGING__GENERATE_TITLES"], env["VIBE_ENABLE_TELEMETRY"]), ("false", "false"))
        self.assertNotIn("MISTRAL_API_KEY", env)

    def test_abandoned_sessions_are_swept_and_fresh_ones_kept(self):
        store = self.dir / "vibe" / "hermes-sessions" / "unified"
        for name, age in (("old", 90000), ("new", 0)):
            (store / name).mkdir(parents=True)
            os.utime(store / name, (time.time() - age,) * 2)
        environment.sweep_sessions(store.parent)
        self.assertEqual([path.name for path in store.iterdir()], ["new"])


if __name__ == "__main__":
    unittest.main()
