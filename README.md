# vibe-acp: Mistral models in Hermes through your signed-in Vibe

One Hermes model call is one turn of Mistral's own `vibe-acp`, with one model call. Vibe signs in and talks to
Mistral. Hermes keeps its agent loop, tools, approvals (Smart Approvals included) and compaction, as with any provider.

Built on [RaphaelRibes/mistral-vibe-acp](https://github.com/RaphaelRibes/mistral-vibe-acp) 0.3.1 (MIT), with the
model catalogue from our earlier hermes-vibe-acp plugin and the stand-in for
Mistral from [KlementXV/hermes-vibe-cli](https://github.com/KlementXV/hermes-vibe-cli) (both MIT). Needs no change to
the Hermes core. Tested with Hermes 1.1.1 and Vibe 3.2.7 on Linux.

## What this fork changes

Compared with RaphaelRibes/mistral-vibe-acp 0.3.1. The idea is his and unchanged: Vibe makes the model call, Hermes runs
the tools. The goal here was to behave in Hermes like any other provider.

| | 0.3.1 | This fork |
| --- | --- | --- |
| **Model calls per turn** | Vibe sends the conversation again to title the session | One |
| **Streaming in Hermes 1.1.1** | Off: Hermes never streams an `acp://` route | On, without a core patch |
| **Errors** | Plain text | Classified for Hermes (`errors.py`): sign-in, rate limit, spent allowance, context too long, ... |
| **Images** | Not sent | Sent to models that support them |
| **Stop button** | The running turn goes on | Ends the turn and everything Vibe started |
| **Models and limits** | Names from a session, limits built in | Names, context limit, thinking levels and image support live from Vibe's catalogue |
| **Allowance** | Not shown | Shown in Hermes' account usage |
| **Token counts** | Zeros when Vibe reports none | Unknown when Vibe reports none |
| **Hermes profiles** | One Vibe sign-in for all | `VIBE_HOME` per profile |
| **Conversations on disk** | Left in Vibe's folder | Deleted after each turn |
| **Unknown model** | Warns and uses Vibe's default | Refused, with the list of offered models |
| **Vibe's own tools** | The model may keep trying them | Stopped after four refusals |

Given up for this: the provider is called `vibe-acp` instead of `mistral-vibe-acp`, it uses Hermes' own provider modules
instead of the public `hermes_sdk` only, so it does not meet the rules of the plugin catalogue, and it is tested on
Linux only.

### Versions

- **1.0.4** The allowance looks like that of every other provider in the model menu.
- **1.0.3** Back to the context limit Vibe recommends (400,000 tokens for the 1M models).
- **1.0.2** Raised that limit to the model's full window. Withdrawn: long conversations use up the allowance faster.
- **1.0.1** A new sign-in counts at once; models and allowance also work before Vibe has written a `config.toml`.
- **1.0.0** Everything in the table.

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
- **Context window.** The smaller of the model's window and the point where Vibe would shorten the conversation itself.
- **Overhead.** Vibe's own system prompt and tools add about 6,500 tokens to each call, mostly read from the cache.

## Tests

`tests/` runs against a fake Vibe, `tests/contract/` against the real one and a local stand-in for Mistral
(`VIBE_CONTRACT_BIN`), `tests/hermes/` inside a Hermes checkout. None needs a key or costs anything. Run the contract
tests after every Vibe update.
