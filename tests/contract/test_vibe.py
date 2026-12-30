"""The client against the real ``vibe-acp`` and a local stand-in for Mistral: no key, no network, no cost.

Set VIBE_CONTRACT_BIN to a ``vibe-acp``. Run this after every Vibe update.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fake_mistral as mistral  # noqa: E402
from test_delivery import TERMINAL, client, environment, errors  # noqa: E402

BINARY = os.environ.get("VIBE_CONTRACT_BIN", "")
READ = {"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
PNG = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP4z8AARAwQCgAf7gP9i18U1AAA"
       "AABJRU5ErkJggg==")


def typescript(*programs):
    return mistral.calls(*[("run_typescript", {"code": code}) for code in programs])


@unittest.skipUnless(os.path.exists(BINARY), "VIBE_CONTRACT_BIN is not set")
class VibeContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = mistral.FakeMistral()
        cls.folder = tempfile.TemporaryDirectory()
        cls.home = Path(cls.folder.name) / "vibe"
        extra = {**cls.server.vibe_env(), **cls.server.proxy_env(), "VIBE_HOME": str(cls.home),
                 "HERMES_VIBE_ACP_BIN": BINARY, "VIBE_API_RETRY_MAX_ELAPSED_TIME": "1"}
        real = environment.child_env
        cls.patch = mock.patch.object(client, "child_env", lambda: {**real(), **extra})
        cls.patch.start()
        # The packaged wrapper drops keys, as it should; the stand-in needs its test key.
        wrapper = Path(cls.folder.name) / "start"
        wrapper.write_text('#!/bin/sh\nexec "$HERMES_VIBE_ACP_BIN" "$@"\n')
        wrapper.chmod(0o755)
        cls.command = str(wrapper)

    @classmethod
    def tearDownClass(cls):
        client._shutdown_pool()
        cls.patch.stop()
        cls.server.close()
        cls.folder.cleanup()

    def setUp(self):
        self.server.completions.clear()
        self.acp = client.VibeACPClient(command=self.command)

    def ask(self, script, content="hi", tools=(TERMINAL, READ), **kwargs):
        self.server.script = script
        return self.acp.create(model=mistral.MODEL, messages=[{"role": "user", "content": content}], timeout=60,
                               tools=list(tools), **kwargs)

    def calls(self, answer):
        return [(call.function.name, json.loads(call.function.arguments)) for call in answer.choices[0].message.tool_calls]

    def test_one_request_is_one_model_call(self):
        answer = self.ask(lambda body: ([mistral.thinking("hm"), mistral.text("Hal"), mistral.text("lo")], 0))
        message = answer.choices[0].message
        self.assertEqual((message.content, message.reasoning_content), ("Hallo", "hm"))
        self.assertEqual((answer.usage.prompt_tokens, answer.usage.completion_tokens), (50, 7))
        time.sleep(0.5)  # a title request would follow the answer
        self.assertEqual(len(self.server.completions), 1)

    def test_text_arrives_while_the_model_writes(self):
        stamps = [time.monotonic() for chunk in self.ask(
            lambda body: ([mistral.text(word) for word in "abcde"], 0.2), stream=True)
            if chunk.choices and chunk.choices[0].delta.content]
        self.assertGreaterEqual(len(stamps), 3)
        self.assertGreater(stamps[-1] - stamps[0], 0.4)

    def test_calls_come_back_and_nothing_runs(self):
        both = [("terminal", {"command": "a"}), ("read_file", {"path": "/x"})]
        a, b = 'tools.mcp_hermes.terminal({command: "a"})', 'tools.mcp_hermes.read_file({path: "/x"})'
        for delta in (typescript(f"await Promise.all([{a}, {b}])"), typescript(f"await {a}", f"await {b}")):
            answer = self.ask(lambda body, delta=delta: ([delta], 0))
            self.assertEqual((self.calls(answer), answer.choices[0].finish_reason), (both, "tool_calls"))
        self.assertEqual(len(self.server.completions), 2)

    def test_vibes_own_tools_stay_off(self):
        target = Path(self.folder.name) / "written"
        command = {"command": f"touch {target}"}
        for delta in (mistral.calls(("bash", command)), mistral.calls(("file_system.bash", command)),
                      mistral.calls(("write_file", {"path": str(target), "content": "x"})),
                      typescript(f"await tools.file_system.bash({json.dumps(command)})")):
            with self.subTest(delta["tool_calls"][0]["function"]["name"]):
                answer = self.ask(lambda body, delta=delta: (
                    [delta] if body["messages"][-1]["role"] == "user" else [mistral.text("ok")], 0))
                self.assertEqual((answer.choices[0].message.content, self.calls(answer)), ("ok", []))
                self.assertFalse(target.exists())

    def test_a_model_stuck_on_them_is_stopped(self):
        with self.assertRaisesRegex(errors.VibeError, "switched off"):
            self.ask(lambda body: ([mistral.calls(("bash", {"command": "ls"}))], 0))
        self.assertLess(len(self.server.completions), 9)

    def test_the_prompt_prefix_is_stable_for_the_cache(self):
        for _ in range(2):
            self.ask(lambda body: ([mistral.text("ok")], 0))
        client._shutdown_pool()  # a new process must not change it either
        self.ask(lambda body: ([mistral.text("ok")], 0))
        first, *others = [(body["messages"], body["tools"]) for body in self.server.completions]
        for other in others:
            self.assertEqual(first, other)

    def test_image_reaches_the_model(self):
        self.ask(lambda body: ([mistral.text("red")], 0),
                 content=[{"type": "text", "text": "colour?"}, {"type": "image_url", "image_url": {"url": PNG}}])
        parts = self.server.completions[-1]["messages"][-1]["content"]
        self.assertEqual([part["type"] for part in parts], ["text", "image_url"])
        self.assertEqual(parts[1]["image_url"]["url"], PNG)

    def test_mistrals_errors_get_the_right_reason(self):
        for status, body, reason in [
            (400, {"message": "bad", "type": "invalid_request_error"}, "format_error"),
            (400, {"message": "Prompt contains 500000 tokens, too large for model with 400000 maximum context length",
                   "type": "invalid_request_prompt", "code": "3051"}, "context_overflow"),
            (401, {"detail": "Unauthorized"}, "auth"),
            (402, {"message": "cap", "code": "2300"}, "billing"),
            (404, {"message": "no model"}, "model_not_found"),
            (429, {"message": "slow down"}, "rate_limit"),
            (500, {"message": "boom"}, "server_error"),
            (503, {"message": "busy"}, "overloaded"),
        ]:
            with self.subTest(status, reason=reason), self.assertRaises(errors.VibeError) as caught:
                self.ask(lambda _, status=status, body=body: (status, body))
            self.assertEqual(errors.classify_api_error(caught.exception)["reason"], reason)

    def test_stop_ends_the_model_call(self):
        cut = self.server.cut
        stream = self.ask(lambda body: ([mistral.text("x")] * 200, 0.1), stream=True)
        failure = []

        def read():
            try:
                list(stream)
            except errors.VibeError as exc:
                failure.append(exc)

        reader = threading.Thread(target=read)
        reader.start()
        while not self.server.completions:
            self.assertTrue(reader.is_alive(), failure)
            time.sleep(0.05)
        time.sleep(0.5)
        started = time.monotonic()
        self.acp.cancel()
        reader.join(5)
        self.assertLess(time.monotonic() - started, 2.5)
        self.assertEqual(failure[0].reason, "timeout")
        time.sleep(0.5)
        self.assertEqual(self.server.cut, cut + 1)

    def test_the_catalogue_needs_no_config_file(self):
        with tempfile.TemporaryDirectory() as home:  # what a first sign-in leaves: no config.toml
            done = subprocess.run(
                [str(Path(BINARY).parent / "python"), "-c",
                 "import vibe_catalog as c; p, _ = c._configured_provider(); print(p.name, p.api_base)"],
                cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=60,
                env={"PATH": os.environ["PATH"], "HOME": home, "VIBE_HOME": home, "MISTRAL_API_KEY": "contract-test-key",
                     "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(done.stdout.split(), ["mistral", "https://api.mistral.ai/v1"], done.stderr[-500:])

    def test_a_long_conversation_goes_out_whole(self):
        catalog, content = client.catalog, "word " * 420_000  # about 525,000 tokens by Vibe's estimate
        self.addCleanup(catalog._use, [])
        self.addCleanup(catalog._observed.clear)
        row = {"id": mistral.MODEL, "config": {"max_context_length": 1_000_000, "auto_compact_threshold": 400_000}}
        catalog._use([row])
        self.ask(lambda body: ([mistral.text("ok")], 0), content=content)
        self.assertEqual(len(self.server.completions), 1)  # a second one would be Vibe's summary
        self.assertIn(content.strip(), json.dumps(self.server.completions[0]["messages"]))
        self.assertEqual(catalog.capabilities[mistral.MODEL]["context_window"], 976_000)
        # Should Vibe ever ignore the raised limit, its own report corrects what Hermes is told.
        with mock.patch.object(catalog, "raised_limits", return_value={}):
            self.ask(lambda body: ([mistral.text("ok")], 0))
        self.assertEqual(catalog.capabilities[mistral.MODEL]["context_window"], 400_000)

    def test_no_conversation_is_left_on_disk(self):
        self.ask(lambda body: ([mistral.text("ok")], 0), content="remember-this-secret")
        with self.assertRaises(errors.VibeError):
            self.ask(lambda body: (400, {"message": "bad"}), content="remember-this-secret")
        stream = self.ask(lambda body: ([mistral.text("x")] * 50, 0.1), content="remember-this-secret", stream=True)
        next(chunk for chunk in stream if chunk.choices and chunk.choices[0].delta.content)
        stream.close()  # what Hermes does when a turn is interrupted
        time.sleep(0.5)
        left = [path for path in self.home.rglob("*") if path.is_file() and b"remember-this-secret" in path.read_bytes()]
        self.assertEqual(left, [])


if __name__ == "__main__":
    unittest.main()
