"""The ``vibe-acp`` process client: spawn, warm pool, sessions and streaming.

Presents the OpenAI-client shape Hermes calls (``client.chat.completions.create``) over one
ACP child chosen by :func:`launcher`. ``protocol.py`` holds the message shaping; this module
owns the process, the JSON-RPC session, the warm pool and the retry policy.

Two behaviours are deliberate and documented in the README:

* **Vibe runs nothing.** Its own tools are switched off (``tools.CHILD_SETTINGS``), every
  permission request is declined, and calls to Hermes' tools go back to Hermes, which applies its
  own approvals. ``tools.py`` explains the hand-off.
* **The child gets a fixed list of variables** (``environment.py``) and nothing else, so no
  Mistral API key can be billed instead of the plan and no provider or bot secret leaves Hermes.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import logging
import os
import queue
import shlex
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import account, catalog
from . import protocol as wire
from .environment import SAVE_DIR, child_env, remove_session, session_store, setting, sweep_sessions
from .errors import AUTH_REQUIRED, CANCELLED, IMAGES_NOT_SUPPORTED, VibeError
from .tools import CHILD_SETTINGS, Handoff, Toolset, empty_workspace

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_COMMAND_ENV = "HERMES_VIBE_ACP_COMMAND"
_ARGS_ENV = "HERMES_VIBE_ACP_ARGS"

#: Keep a started process this long after its last call; 0 disables pooling.
_WARM_IDLE_SECONDS = float(os.getenv("HERMES_VIBE_ACP_WARM_IDLE") or 900)
#: Idle processes kept ready; extra ones are terminated on release.
_MAX_WARM = max(1, int(os.getenv("HERMES_VIBE_ACP_WARM_MAX") or 2))
_POOL_ENABLED = (os.getenv("HERMES_VIBE_ACP_WARM") or "1").strip().lower() not in ("0", "false", "no", "off")
#: Extra tries after the first when its transport failed transiently (TLS handshake,
#: connection reset, timeouts). Retries stop at the first non-transient error.
#: One is enough: Vibe retries the network by itself, and Hermes retries the whole call.
_PROMPT_RETRIES = max(1, int(os.getenv("HERMES_VIBE_ACP_RETRIES") or 1))
#: Base seconds between retries; doubled each attempt (jittered up to 1.5x).
_PROMPT_RETRY_BASE = float(os.getenv("HERMES_VIBE_ACP_RETRY_BASE") or 1.0)
_EVENT_KINDS = {"agent_message_chunk": "text", "agent_thought_chunk": "reasoning"}


def _declined(message_id: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "result": {"outcome": {"outcome": "cancelled"}}}


def launcher() -> str:
    """The command to spawn: ``HERMES_VIBE_ACP_COMMAND``, else the wrapper beside this file, which finds Vibe."""
    return setting(_COMMAND_ENV) or str(_HERE / "bin" / "vibe-acp-clean")


# Warm children live at module scope: Hermes builds a fresh client for each model call
# (``reuse_evict`` evicts the previous one), so an instance pool would be discarded between
# two turns of the same conversation.
_POOL: list[wire.WarmProcess] = []
_POOL_LOCK = threading.Lock()
_REAPER: threading.Thread | None = None


def _reap_idle() -> None:
    """Drop dead children and terminate the ones idle past ``_WARM_IDLE_SECONDS``."""
    while True:
        time.sleep(60)
        cutoff = time.monotonic() - _WARM_IDLE_SECONDS
        with _POOL_LOCK:
            keep = [warm for warm in _POOL if warm.alive() and warm.last_used > cutoff]
            dropped = [warm for warm in _POOL if warm not in keep]
            _POOL[:] = keep
        for warm in dropped:
            warm.stop()


def _shutdown_pool() -> None:
    with _POOL_LOCK:
        warm, _POOL[:] = tuple(_POOL), []
    for process in warm:
        process.stop()


def _ensure_reaper() -> None:
    global _REAPER
    if _REAPER is None:
        _REAPER = threading.Thread(target=_reap_idle, name="vibe-acp-reaper", daemon=True)
        _REAPER.start()
        atexit.register(_shutdown_pool)


class VibeACPClient:
    """OpenAI-client facade over one ``vibe-acp`` ACP child (pooled and streamed).

    Keyword arguments are the ones Hermes passes to a provider client (``api_key``,
    ``base_url``, ``command``, ``args``, …); unknown keys are tolerated because
    the core adds to that mapping over time.
    """

    #: Declared for agent/auxiliary_client.py: this shim drives an ACP subprocess over stdio,
    #: so it is already a complete client (never re-dispatch through a wire adapter).
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    marker_base_url = "acp://vibe"
    placeholder_model = "vibe-acp"  # "session default": never sent as a model selection
    label = "Mistral Vibe (ACP)"
    missing_command_hint = (
        "Install Mistral Vibe with `uv tool install --python 3.14 mistral-vibe`, "
        "then sign in with `hermes model`."
    )
    auth_required_hint = "Sign in from the app's account settings or with `hermes model`."

    def __init__(
        self, *, api_key: str | None = None, base_url: str | None = None,
        default_headers: dict[str, str] | None = None, acp_command: str | None = None,
        acp_args: list[str] | None = None, command: str | None = None,
        args: list[str] | None = None, select_model: bool = True,
        timeout_cap: float | None = None, **_: Any,
    ) -> None:
        self.api_key, self.base_url = api_key or self.placeholder_model, base_url or self.marker_base_url
        self._default_headers = dict(default_headers or {})
        self._select_model = select_model
        self._timeout_cap = timeout_cap
        self._command = acp_command or command or launcher()
        # Read here, in the context of the profile the client is built for; a call may run in another thread.
        self._env = child_env()
        self._store = session_store(self._env)
        self._epoch = 0
        override = (os.getenv(_ARGS_ENV) or "").strip()
        self._args = list(acp_args or args or (shlex.split(override) if override else []))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.is_closed = False
        self._active_processes: set[subprocess.Popen[str]] = set()
        self._active_process_lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def cancel(self) -> None:
        """Stop the running calls now. Hermes calls this for its Stop button and its stalled-call watchdog."""
        with self._active_process_lock:
            self._epoch += 1
            procs, self._active_processes = tuple(self._active_processes), set()
        for proc in procs:
            wire.stop_process(proc)

    def close(self) -> None:
        """Close this instance only; pooled children belong to the next client."""
        self.is_closed = True
        self.cancel()

    def _deadline(self, seconds: float) -> wire.ActivityDeadline:
        epoch = self._epoch
        return wire.ActivityDeadline(seconds, cancelled=lambda: self._epoch != epoch)

    def _spawn(self, limits: dict[str, str]) -> subprocess.Popen[str]:
        self._store.mkdir(mode=0o700, parents=True, exist_ok=True)
        env = {**self._env, **CHILD_SETTINGS, **limits, SAVE_DIR: str(self._store)}
        try:
            proc = subprocess.Popen(
                [self._command] + self._args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=empty_workspace(), env=env, start_new_session=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not start {self.label} command '{self._command}'. {self.missing_command_hint}"
            ) from exc
        if proc.stdin is None or proc.stdout is None:
            proc.kill()
            raise RuntimeError(f"{self.label} process did not expose stdin/stdout pipes.")
        with self._active_process_lock:
            self._active_processes.add(proc)
        return proc

    # -- JSON-RPC plumbing -------------------------------------------------

    @staticmethod
    def _request_error(method: str, err: Any) -> VibeError:
        err = err if isinstance(err, dict) else {"message": err}
        code, text = err.get("code"), f"Mistral Vibe (ACP) {method} failed: {err.get('message') or err}"
        if code == AUTH_REQUIRED:
            account.note(False)
            text = f"{text} {VibeACPClient.auth_required_hint}"
        return VibeError(text, code=code, data=err.get("data"))

    def _early_exit_error(self, stderr_text: str) -> str | None:
        """A sign-in hint when the CLI died because nobody is signed in."""
        lowered = stderr_text.lower()
        if any(marker in lowered for marker in ("not logged in", "unauthorized", "401", "no api key")):
            return f"{self.label} is not signed in. {self.auth_required_hint}"
        return None

    def _handle_server_message(
        self, msg: dict[str, Any], *, process: Any, on_event: Any = None,
        handoff: Handoff | None = None,
    ) -> bool:
        """Consume a server-to-client message; True when handled (notification or request answered).

        ``on_event(kind, text)`` receives each reply (``"text"``) and thought (``"reasoning"``) piece.
        """
        method = msg.get("method")
        if not isinstance(method, str):
            return False
        if method == "session/update":
            update = (msg.get("params") or {}).get("update") or {}
            if handoff is not None:
                handoff.note(update)
            content = update.get("content") or {}
            text = str(content.get("text") or "") if isinstance(content, dict) else ""
            kind = _EVENT_KINDS.get(str(update.get("sessionUpdate") or "").strip())
            if text and kind and on_event is not None:
                on_event(kind, text)
            return True
        if process.stdin is None:
            return True
        message_id = msg.get("id")
        if method == "session/request_permission":
            if handoff is not None and handoff.owns(msg.get("params") or {}):
                handoff.held.append(message_id)
                return True
            return self._reply(process, _declined(message_id))
        return self._reply(process, {"jsonrpc": "2.0", "id": message_id,
                                     "error": {"code": -32601, "message": f"ACP client method '{method}' is not supported."}})

    @staticmethod
    def _reply(process: Any, payload: dict[str, Any]) -> bool:
        if process.stdin is not None:
            process.stdin.write(json.dumps(payload) + "\n")
            process.stdin.flush()
        return True

    # -- warm process pool -------------------------------------------------

    def sign_in_status(self, *, timeout_seconds: float = 30.0) -> bool:
        """Ask Vibe whether an account is signed in (no session, no inference)."""
        self.is_closed = False
        deadline = self._deadline(timeout_seconds)
        warm = self._acquire_warm(deadline)
        try:
            answer = self._request(warm, "_auth/status", {}, deadline=deadline) or {}
        except BaseException:
            self._discard_warm(warm)
            raise
        signed_in = bool(answer.get("authenticated"))
        if signed_in:
            self._release_warm(warm)
        else:  # it would not notice a later sign-in
            self._discard_warm(warm)
        account.note(signed_in)
        return signed_in

    def _acquire_warm(self, deadline: Any) -> wire.WarmProcess:
        """A started process from the pool, or a fresh one; ``initialize`` runs once.
        """
        # The environment is part of the key: another profile's login lives in another VIBE_HOME.
        limits = catalog.raised_limits()
        key = (self._command, tuple(self._args), tuple(sorted({**self._env, **limits}.items())))
        while True:
            with _POOL_LOCK:
                warm = next((entry for entry in reversed(_POOL) if entry.key == key), None)
                if warm is not None:
                    _POOL.remove(warm)
            if warm is None:
                break
            if warm.alive() and (time.monotonic() - warm.last_used) <= _WARM_IDLE_SECONDS:
                # Track it again, or close() could not stop a turn running on it.
                with self._active_process_lock:
                    self._active_processes.add(warm.proc)
                return warm
            warm.stop()
        _ensure_reaper()
        sweep_sessions(self._store)
        fresh = wire.WarmProcess(self._spawn(limits), key)
        try:
            self._request(fresh, "initialize", wire.INITIALIZE_PARAMS, deadline=deadline)
        except Exception:
            self._discard_warm(fresh)
            raise
        return fresh

    def _release_warm(self, warm: wire.WarmProcess) -> None:
        """Park a healthy process for the next call, making room by stopping the oldest one."""
        warm.last_used = time.monotonic()
        if not _POOL_ENABLED or not warm.alive():
            self._discard_warm(warm)
            return
        # The instance may be evicted (``reuse_evict``) between calls; a process it still
        # tracks would be killed by its close(), so hand it to the pool only.
        with self._active_process_lock:
            self._active_processes.discard(warm.proc)
        with _POOL_LOCK:
            _POOL.append(warm)
            surplus = _POOL[:-_MAX_WARM]
            del _POOL[:-_MAX_WARM]
        for old in surplus:
            old.stop()

    def _discard_warm(self, warm: wire.WarmProcess) -> None:
        wire.stop_process(warm.proc)
        with self._active_process_lock:
            self._active_processes.discard(warm.proc)

    def _send(self, warm: wire.WarmProcess, payload: dict[str, Any]) -> None:
        try:
            warm.proc.stdin.write(json.dumps(payload) + "\n")
            warm.proc.stdin.flush()
        except OSError as exc:
            raise RuntimeError(f"{self.label} stopped reading: {exc}") from exc

    def _request(
        self, warm: wire.WarmProcess, method: str, params: dict[str, Any], *, deadline: Any,
        on_event: Any = None, watch: Any = None, handoff: Handoff | None = None,
    ) -> Any:
        """One JSON-RPC call on a warm process, answering server messages meanwhile."""
        request_id = warm.next_id()
        self._send(warm, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        while not wire.expired(deadline):
            if deadline.cancelled():
                raise VibeError(CANCELLED, reason="timeout")
            if warm.proc.poll() is not None:
                break
            if handoff is not None and handoff.ready():
                self._stop_turn(warm, params["sessionId"], handoff)
            if handoff is not None and handoff.stuck():
                raise VibeError(f"{self.label}: the model kept calling Vibe's own tools, which are switched off.",
                                reason="server_error")
            try:
                msg = warm.inbox.get(timeout=0.1)
            except queue.Empty:
                # A tool call runs wire-silent between its tool_call and its tool_call_update:
                # the child is working, so it is not a stall.
                if watch is not None and watch.busy():
                    wire.touch(deadline)
                continue
            wire.touch(deadline)
            if watch is not None and msg.get("method") == "session/update":
                update = (msg.get("params") or {}).get("update")
                if isinstance(update, dict):
                    if update.get("sessionUpdate") == "usage_update" and isinstance(update.get("size"), int):
                        warm.limit = update["size"]
                    watch.note_event(str(update.get("sessionUpdate") or "").strip(), update)
            if self._handle_server_message(
                msg, process=warm.proc, on_event=on_event, handoff=handoff,
            ) or msg.get("id") != request_id:
                continue
            if "error" in msg:
                raise self._request_error(method, msg.get("error") or {})
            return msg.get("result")
        if deadline.cancelled():
            raise VibeError(CANCELLED, reason="timeout")
        self._raise_exit(warm, method)

    def _stop_turn(self, warm: wire.WarmProcess, session_id: str, handoff: Handoff) -> None:
        """End the Vibe turn at its tool calls. Cancel first: a bare refusal would let it go on."""
        handoff.stopped = True
        self._send(warm, {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": session_id}})
        for message_id in handoff.held:
            self._send(warm, _declined(message_id))

    def _raise_exit(self, warm: wire.WarmProcess, method: str) -> None:
        if warm.proc.poll() is not None:
            stderr_text = "\n".join(warm.stderr_tail).strip()
            if (vendor_error := self._early_exit_error(stderr_text)) is not None:
                raise VibeError(vendor_error, reason="auth")
            raise RuntimeError(
                f"{self.label} process exited early: {stderr_text or f'exit code {warm.proc.returncode}'}"
            )
        raise TimeoutError(f"Timed out waiting for {self.label} response to {method}.")

    # -- sessions ----------------------------------------------------------

    @contextlib.contextmanager
    def _session(self, deadline: Any, toolset: Toolset | None = None):
        """Yield ``(session, warm process)``; the process is reused only after a clean exit.

        Without a ``toolset`` the session only reads what Vibe advertises and takes no prompt.
        """
        session, clean = {}, False
        warm = self._acquire_warm(deadline)
        try:
            try:
                session = self._new_session(warm, deadline, toolset)
            except VibeError:
                raise
            except (RuntimeError, TimeoutError):
                if deadline.cancelled():
                    raise
                # The pooled process may have died between calls; one retry on a fresh child.
                self._discard_warm(warm)
                warm = self._acquire_warm(deadline)
                session = self._new_session(warm, deadline, toolset)
            yield session, warm
            clean = True
        except VibeError as exc:
            # An error Vibe reported itself ended the turn properly. Anything else can leave the child in the
            # middle of a turn: never reuse it.
            # Vibe looks for the sign-in once, at its start: a signed-out child would stay signed out.
            clean = exc.code is not None and exc.reason != "auth"
            raise
        finally:
            session_id = str(session.get("sessionId") or "")
            if clean and session_id:
                # Ends the session's tool list process too, and removes the copy of the conversation that Vibe
                # keeps on disk; the child itself stays warm.
                try:
                    self._request(warm, "session/delete", {"sessionId": session_id}, deadline=self._deadline(10))
                except (RuntimeError, TimeoutError) as exc:
                    logger.debug("%s: session not deleted: %s", self.label, exc)
                    clean = False
            if clean:
                self._release_warm(warm)
            else:
                self._discard_warm(warm)
                remove_session(self._store, session_id)

    def _new_session(self, warm: wire.WarmProcess, deadline: Any, toolset: Toolset | None) -> dict[str, Any]:
        session = self._request(
            warm, "session/new", {"cwd": empty_workspace(), "mcpServers": toolset.servers() if toolset else []},
            deadline=deadline,
        ) or {}
        if not str(session.get("sessionId") or "").strip():
            raise RuntimeError(f"{self.label} did not return a sessionId.")
        account.note(True)
        if toolset is not None:
            self._require_ask_mode(warm, session, deadline)
        return session

    def _require_ask_mode(self, warm: wire.WarmProcess, session: dict[str, Any], deadline: Any) -> None:
        """Make Vibe ask before it runs anything, or refuse to send the prompt.

        The settings in ``CHILD_SETTINGS`` already block its own tools; this holds if a Vibe
        release renames one of them.
        """
        if "ask" not in wire.option_values(session, "mode"):
            raise RuntimeError(f"{self.label} offers no 'ask' mode, so its own tools could run without "
                               "approval. Update Mistral Vibe.")
        params = {"sessionId": session["sessionId"], "configId": "mode", "value": "ask"}
        if not wire.already_set(session, params):
            self._request(warm, "session/set_config_option", params, deadline=deadline)

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        """Return the models this account may select, from a short-lived session (no inference)."""
        self.is_closed = False
        with self._session(self._deadline(timeout_seconds)) as (session, _):
            return wire.session_model_ids(session)

    def _apply_model(self, warm: wire.WarmProcess, session: dict[str, Any], model: str, deadline: Any) -> None:
        if not self._select_model or not model or model == self.placeholder_model:
            return
        offered = wire.session_model_ids(session)
        if not offered:
            return
        selection = wire.model_selection_request(session, model, placeholder=self.placeholder_model)
        if selection is None:
            raise VibeError(f"{self.label} does not offer the model {model!r}. Offered: {', '.join(offered)}.",
                            reason="model_not_found")
        if not wire.already_set(session, selection[1]):
            answer = self._request(warm, selection[0], selection[1], deadline=deadline) or {}
            # The levels Vibe offers next are those of the new model.
            if answer.get("configOptions"):
                session["configOptions"] = answer["configOptions"]

    def _apply_thinking(self, warm: wire.WarmProcess, session: dict[str, Any], effort: str, deadline: Any) -> None:
        """Select ``effort`` through the agent's thinking option, if it offers one."""
        allowed = wire.option_values(session, "thinking")
        level = wire.pick_level(effort, allowed) if effort and allowed else ""
        if not level:
            return
        params = {"sessionId": session["sessionId"], "configId": "thinking", "value": level}
        if wire.already_set(session, params):
            return
        try:
            self._request(warm, "session/set_config_option", params, deadline=deadline)
            wire.debug(f"asked {effort!r}; sent {level!r}")
        # Same degradation policy as the model choice: a refused level must not fail the turn.
        except VibeError as exc:
            if exc.reason:
                raise
            logger.warning("%s could not apply thinking level %r: %s", self.label, level, exc)

    # -- completions -------------------------------------------------------

    def create(
        self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
        timeout: Any = None, stream: bool = False, reasoning_effort: Any = None, extra_body: Any = None,
        tools: Any = None, tool_choice: Any = None, **_: Any,
    ) -> Any:
        """One model call, streamed or not, as the OpenAI client shape Hermes expects.

        A turn ends with text, or with calls to Hermes' ``tools`` for Hermes to run.
        """
        effort = wire.requested_effort(reasoning_effort, extra_body)
        wire.debug(f"arrived: model={model!r} stream={stream!r} effort={effort!r}")
        seconds = wire.effective_timeout(timeout)
        if self._timeout_cap is not None:
            seconds = min(seconds, self._timeout_cap)
        # One budget for the whole turn, shared by its attempts, and taken now: a stop that comes before the
        # first chunk is read still counts.
        events = self._turn(model=str(model or "").strip(), messages=messages, effort=effort,
                            replayable=not stream, toolset=Toolset(tools, tool_choice), deadline=self._deadline(seconds))
        label_model = model or self.placeholder_model
        return self._chunks(events, label_model) if stream else self._completion(events, label_model)

    @staticmethod
    def _chunks(events: Any, model: str):
        """OpenAI-shaped chunks for ``stream=True``."""
        usage, finish = None, "stop"
        for kind, piece in events:
            if kind == "text":
                yield wire.text_chunk(piece, model)
            elif kind == "stop":
                finish = piece
            elif kind == "calls":
                finish = "tool_calls"
                yield wire.tool_calls_chunk(piece, model)
            elif kind == "usage":
                usage = piece
            else:
                # A keepalive is an empty reasoning delta: it only stamps liveness.
                yield wire.reasoning_chunk(piece, model)
        yield wire.text_chunk("", model, finish_reason=finish)
        yield wire.usage_chunk(model, usage)

    @staticmethod
    def _completion(events: Any, model: str) -> Any:
        """The same turn collected into one response."""
        parts: dict[str, list[str]] = {"text": [], "reasoning": []}
        usage, calls, finish = None, [], "stop"
        for kind, piece in events:
            if kind == "restart":
                parts = {"text": [], "reasoning": []}
            elif kind == "usage":
                usage = piece
            elif kind == "stop":
                finish = piece
            elif kind == "calls":
                calls = wire.tool_calls(piece)
            elif kind in parts:
                parts[kind].append(piece)
        reasoning = "".join(parts["reasoning"]) or None
        message = SimpleNamespace(
            content="".join(parts["text"]), tool_calls=calls, reasoning=reasoning,
            reasoning_content=reasoning, reasoning_details=None,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if calls else finish)],
            usage=wire.usage_namespace(usage), model=model,
        )

    # -- streaming ---------------------------------------------------------

    def _iter_prompt_stream(
        self, warm: wire.WarmProcess, session_id: str, prompt: list[dict[str, str]], deadline: Any, toolset: Toolset,
    ):
        """Yield ``("text"|"reasoning", piece)`` or ``("keepalive", "")`` as they land, then calls and usage."""
        handoff = Handoff(toolset)
        sink: list[tuple[str, str]] = []
        params = {"sessionId": session_id, "prompt": prompt}

        # The pump blocks while it waits; drain ``sink`` between messages by driving the
        # request from a worker thread so the caller can yield as chunks land.
        result: dict[str, Any] = {}
        error: dict[str, BaseException] = {}
        watch = wire.ProgressWatch()

        def run() -> None:
            try:
                result["value"] = self._request(
                    warm, "session/prompt", params, deadline=deadline,
                    on_event=lambda kind, text: sink.append((kind, text)), watch=watch, handoff=handoff,
                )
            except BaseException as exc:  # noqa: BLE001 - transported to the caller
                error["value"] = exc
            finally:
                result["done"] = True

        worker = threading.Thread(target=run, name="vibe-acp-stream", daemon=True)
        worker.start()
        last_output = time.monotonic()
        while True:
            while sink:
                last_output = time.monotonic()
                yield sink.pop(0)
            if result.get("done"):
                break
            if wire.HEARTBEAT_SECONDS > 0 and time.monotonic() - last_output >= wire.HEARTBEAT_SECONDS and watch.busy():
                # An empty delta only stamps liveness: Hermes counts it as stream activity
                # instead of showing "no output" while a tool runs.
                last_output = time.monotonic()
                yield ("keepalive", "")
            time.sleep(0.02)
        while sink:
            yield sink.pop(0)
        if "value" in error:
            raise error["value"]
        if calls := handoff.calls():
            yield ("calls", calls)
        response = result.get("value")
        if isinstance(response, dict) and response.get("stopReason") == "max_tokens":
            yield ("stop", "length")
        yield ("usage", response.get("usage") if isinstance(response, dict) else None)

    def _turn(self, *, model: str, messages: Any, effort: str, replayable: bool,
              toolset: Toolset, deadline: Any):
        """Yield the events of one turn, retrying transient transport failures on a fresh process.

        Every retry is a new model call under the plan, so an error that is not transient is
        raised at once. A streamed turn is not retried once output was shown; a collected one
        (``replayable``) starts over after a ``("restart", "")`` event.
        """
        self.is_closed = False
        def prompt_blocks(vision: bool) -> list[dict[str, str]]:
            shown, images = wire.split_images(messages or [], vision=vision)
            return [{"type": "text", "text": wire.format_messages_as_prompt(shown, toolset.instructions())}, *images]

        prompt = prompt_blocks(True)
        attempts = 0
        delay = _PROMPT_RETRY_BASE
        while True:
            attempts += 1
            emitted = False
            try:
                with self._session(deadline, toolset) as (session, warm):
                    # In this order: selecting a model resets the level to that model's default.
                    self._apply_model(warm, session, model, deadline)
                    self._apply_thinking(warm, session, effort, deadline)
                    warm.limit = None
                    for kind, piece in self._iter_prompt_stream(
                        warm, session["sessionId"], prompt, deadline, toolset,
                    ):
                        emitted = emitted or kind in ("text", "reasoning", "calls")
                        yield kind, piece
                    catalog.note_limit(model, warm.limit)
                return
            except Exception as exc:
                shown = emitted and not replayable
                if getattr(exc, "code", None) == IMAGES_NOT_SUPPORTED and len(prompt) > 1:
                    # Vibe refused before any model call: the same request with a note in place of each image.
                    prompt = prompt_blocks(False)
                    continue
                if deadline.cancelled() or shown or wire.expired(deadline) or not wire.is_transient(exc):
                    raise
                if attempts > _PROMPT_RETRIES:
                    raise RuntimeError(f"{self.label}: {wire.exhausted_message(attempts, exc)}") from exc
                wire.debug(f"attempt {attempts} failed ({type(exc).__name__}: {exc}); retrying")
            if emitted:
                yield "restart", ""
            time.sleep(delay * (1 + (time.monotonic() % 1) * 0.5))
            delay = min(delay * 2, 30.0)
