# vibe-acp: Mistral models in Hermes through your signed-in Vibe

One Hermes model call is one turn of Mistral's own `vibe-acp`, with one model call. Vibe signs in and talks to
Mistral. Hermes keeps its agent loop, tools, approvals (Smart Approvals included) and compaction, as with any provider.

Built on [RaphaelRibes/mistral-vibe-acp](https://github.com/RaphaelRibes/mistral-vibe-acp) 0.3.1 (MIT), with the
model catalogue from our earlier hermes-vibe-acp plugin and the stand-in for
Mistral from [KlementXV/hermes-vibe-cli](https://github.com/KlementXV/hermes-vibe-cli) (both MIT). Needs no change to
the Hermes core. Tested with Hermes 1.1.1 and Vibe 3.2.7 on Linux.

## How a call runs

1. A warm `vibe-acp` process opens a fresh session. Hermes' tools are listed to it by a small MCP server that can only list.
2. The conversation goes out as one message; text and reasoning stream back.
3. When the model calls a Hermes tool, Vibe announces it. The plugin stops the Vibe turn and returns an ordinary tool
   call; Hermes approves and runs it, and the result is part of the next call.
4. The session is deleted, so Vibe keeps no copy of the conversation.

Vibe's own shell, file and web tools stay switched off. It still shows them to the model, and its system prompt cannot
be replaced. A model that calls one is refused, which costs one extra model call; after four the turn is stopped.

## Settings (the profile's `.env`)

| Variable | Meaning |
| --- | --- |
| `VIBE_HOME` | Vibe's folder with the sign-in. Default `~/.vibe`. Each profile needs its own line. |
| `HERMES_VIBE_ACP_BIN` (or `VIBE_ACP_BIN`) | Path of `vibe-acp`, when it is not on `PATH` |
| `HERMES_VIBE_ACP_COMMAND` | Another command instead of the wrapper `bin/vibe-acp-clean` |

These are read from the process environment only: `HERMES_VIBE_ACP_WARM` (`0` = no warm processes),
`HERMES_VIBE_ACP_WARM_MAX` (2), `HERMES_VIBE_ACP_WARM_IDLE` (900 s), `HERMES_VIBE_ACP_IDLE` (300 s of silence),
`HERMES_VIBE_ACP_MAX` (2700 s per call), `HERMES_VIBE_ACP_THINKING` (one level for every call), `HERMES_VIBE_ACP_DEBUG` (a trace file).

No longer used: `VIBE_ACP_APPROVAL`, `VIBE_ACP_APPROVAL_ALLOWLIST`, `VIBE_ACP_TOOLS`, `VIBE_ACP_STREAMING`,
`VIBE_ACP_MODEL`, `VIBE_ACP_MODELS`, `VIBE_ACP_KEY_ENV`. API keys are never passed to Vibe.

## Good to know

- **Billing.** Whether these calls count toward the Vibe allowance is Mistral's decision and not guaranteed.
- **Images.** PNG, JPEG, GIF and WebP, the last eight of a request, when the model supports them.
- **Context window.** Read live from Vibe's model catalogue, minus the 24,000 tokens Vibe reserves: 1,024,576 for a
  1M model. Vibe would by default replace a conversation with its own summary at 400,000; the plugin moves that point
  up, so only Hermes compacts. Vibe reports the limit it really uses, and a lower one is passed on to Hermes. Long
  conversations use up the allowance faster; `model.context_length` or `compression.threshold` in Hermes keep them shorter.
- **Overhead.** Vibe's own system prompt and tools add about 6,500 tokens to each call, mostly read from the cache.

## Tests

`tests/` runs against a fake Vibe, `tests/contract/` against the real one and a local stand-in for Mistral
(`VIBE_CONTRACT_BIN`), `tests/hermes/` inside a Hermes checkout. None needs a key or costs anything. Run the contract
tests after every Vibe update.
