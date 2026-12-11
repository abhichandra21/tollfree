# tollfree

[![test](https://github.com/abhichandra21/tollfree/actions/workflows/test.yml/badge.svg)](https://github.com/abhichandra21/tollfree/actions/workflows/test.yml)

Use your own Claude or ChatGPT subscription from your own programs.

tollfree is a small local service that looks like the OpenAI API and the Anthropic API.
Point the SDK you already use at it, and each request is answered by the vendor's own CLI, signed in to your plan:

```diff
- client = openai.OpenAI()
+ client = openai.OpenAI(base_url="http://127.0.0.1:8096/v1", api_key="<tollfree key>")
```

| Provider | CLI | Subscription | Status |
|---|---|---|---|
| `claude` | `claude` (Claude Code) | Claude Pro | working |
| `codex` | `codex` | ChatGPT | working |
| `agy` | `agy` | Google Antigravity | code ready, switched off (see [agy](#agy)) |

It is bring-your-own-subscription: one person, their own plan, their own machine (see [Terms](#terms)).
It runs on one Linux host with systemd, and was built for [Streamline](https://github.com/abhichandra21/streamline) and a private house-hunting tool on the same host.

## How it works

Each request starts one CLI process, in a fresh private temp folder, and the process is killed and cleaned up when the request ends.
tollfree passes the prompt and images on stdin or as files, reads the CLI's machine-readable output, and turns it back into the caller's API shape.

What it guarantees:

- **Official CLIs only, unmodified.** tollfree never reads or forwards their login tokens and never sits between a CLI and its vendor.
- **No substitution.** A request names one model, such as `claude/haiku-5-5`, and is served by that model or fails. No default model, no fallback, no switching provider.
- **No paid usage.** The CLI gets an allowlisted environment, so no API key can reach it. Before a provider's first call, its login must be a subscription (`claude auth status`, `codex login status`); an API-key or cloud login gets 401 `logged_out` and nothing runs. A Claude call that reports overage use fails with 402 and blocks Claude until the window resets.
- **A usage cutoff.** When a plan window reaches `stop_at_percent` (default 80), new requests get 429 until it resets, so some allowance is left for you. A reading only comes with a call, so while blocked one request every 5 minutes goes through to take a fresh one; a plan reset by hand (claude.ai's "Reset for free") lifts the cutoff on that reading. An overage block lets nothing through.
- **Loud, specific errors.** Every failure has its own status and type. Errors a retry would not fix carry `x-should-retry: false`, so the SDKs do not retry them and spend quota again.

## Calling it

It listens on `127.0.0.1:8096` and takes one API key, sent as `Authorization: Bearer <key>` or `x-api-key: <key>`.

Anthropic SDK:

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8096", api_key="<tollfree key>")
reply = client.messages.create(
    model="claude/haiku-5-5",
    max_tokens=300,
    messages=[{"role": "user", "content": "Say pong."}],
)
```

OpenAI SDK:

```python
import openai

client = openai.OpenAI(base_url="http://127.0.0.1:8096/v1", api_key="<tollfree key>")
reply = client.chat.completions.create(
    model="codex/gpt-5.6-luna",
    messages=[{"role": "user", "content": "Say pong."}],
)
```

Model ids always carry the provider prefix, because agy also serves Claude models and a bare id could quietly switch vendor.

| Endpoint | Shape |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/messages` | Anthropic Messages |
| `GET /v1/models` | configured models, each marked available or not, with the reason |
| `GET /health` | per provider: CLI found and its version, login type, last success, last error, usage readings and queue (agy, not registered, shows placeholders) |

Every endpoint needs the key, `/health` included.

### What a request may contain

v1 serves what the two clients send.
Anything not listed is rejected with 400 `unsupported` naming the field, before any CLI runs.

| Meaning | OpenAI field | Anthropic field |
|---|---|---|
| Model | `model` | `model` |
| System prompt | one `system` or `developer` message, first | `system` |
| User input | exactly one `user` message | exactly one `user` message |
| Images (up to 20) | `image_url` parts with a `data:image/...;base64,` URL | `image` blocks with base64 source |
| Output limit | `max_tokens` or `max_completion_tokens` | `max_tokens` |
| Thinking | `reasoning_effort` | `thinking`, `output_config.effort` |
| JSON output | `response_format` with `json_schema` | `output_config.format` with `json_schema` |
| Accepted but ignored | `temperature`, `top_p`, `user`, `metadata`, `stream: false` | `temperature`, `metadata`, `anthropic-version` and `anthropic-beta` headers |
| Rejected | `stream: true`, `tools`, `tool_choice`, `functions`, `n > 1`, `logprobs`, `stop` | `stream: true`, `tools`, `tool_choice`, `stop_sequences`, `fallbacks`, a prefilled assistant message |

Behavior worth knowing:

- **`max_tokens`** is enforced on Claude and the stop reason is real. codex and agy have no output limit, so it is accepted, not applied, and listed in the `tollfree-ignored` header.
- **Thinking** defaults to the lowest level. The Claude 5.5 models cannot turn thinking off, so a request for "off" is served at their adaptive minimum and `thinking` is listed in `tollfree-ignored`.
- **JSON-schema replies** are validated against the schema. A reply that does not match fails with 502 `schema_mismatch`; nothing is coerced or retried.
- **Refusals** come back as normal replies in the API's own shape (Anthropic `stop_reason: refusal`, OpenAI `finish_reason: content_filter`).

Response headers: `tollfree-request-id`, `tollfree-provider`, `tollfree-native-model`, `tollfree-ignored` when something was ignored, `tollfree-usage: unavailable` when token counts are missing (for example on a Claude call cut off at `max_tokens`; the body then shows 0 output tokens even though text came back), and on Claude `tollfree-upstream-requests` (1 normally, at most 2 on a call cut off at `max_tokens` or on a JSON-schema call where the model first wrote its reply as text and the CLI asked again).

### Errors

| Situation | Status | `type` | Retry? |
|---|---|---|---|
| Wrong or missing key | 401 | `unauthorized` | no |
| Unknown model, unsupported field | 400 | `unsupported` | no |
| Plan window used up | 429 | `plan_limit` | no |
| tollfree's usage cutoff reached | 429 | `usage_reserve` | no |
| Would use paid overage or credits | 402 | `billing` | no |
| CLI logged out, or logged in with an API key | 401 | `logged_out` | no |
| CLI not installed | 503 | `provider_missing` | no |
| Waited in the queue too long | 503 | `busy` | yes |
| Vendor overloaded or 5xx | 503 | `upstream_unavailable` | yes |
| CLI crashed or gave unreadable output | 502 | `provider_error` | no |
| A different model answered | 502 | `model_mismatch` | no |
| Reply does not match the schema | 502 | `schema_mismatch` | no |
| Call ran past its deadline | 504 | `timeout` | no |

The 429s carry `retry-after` and the reset time.

## Configuration

Copy `config.example.yaml` somewhere outside the repo (the deploy script expects `~/.config/tollfree/config.yaml`).
It sets:

- `listen`: must be a loopback address.
- `api_key_file`: a file holding the one key clients send. Create it with mode 600.
- `state_dir`: where tollfree keeps its own CLI logins (default `~/.local/share/tollfree`).
- `providers`: per provider, `stop_at_percent` (default 80, `null` turns the cutoff off), `max_concurrent` (default 1), `queue_timeout_s` (default 60) and `timeout_s` (default 300, agy 600).
- `models`: the model registry. Each entry names its provider, the native model id, and what it supports (`max_tokens: enforced | hint | unsupported`, the `thinking` levels and `default_thinking`, `json_schema`, `images`).

Only list models your plan includes. On Claude Pro that leaves out Fable and the 1M-context routes, which bill usage credits.
Also turn off usage credits in your Claude account (claude.ai, Settings, Usage), and check it now and then.

## Installing on the host

Needs Python 3.12 or newer, systemd, and the `claude` and `codex` CLIs installed for the user tollfree will run as.

1. Clone the repo and build the venv:

   ```sh
   python3 -m venv .venv
   .venv/bin/pip install -e .
   ```

2. Sign in to each CLI once with tollfree's own login folders, so tollfree never shares a login with your everyday use:

   ```sh
   CLAUDE_CONFIG_DIR=~/.local/share/tollfree/claude claude auth login --claudeai
   CODEX_HOME=~/.local/share/tollfree/codex codex login --device-auth
   ```

3. Write the config and the key file (see [Configuration](#configuration)).

4. Install the systemd units. Run it once without `--enable` to check the paths it prints, then again with it:

   ```sh
   sudo deploy/install.sh
   sudo deploy/install.sh --enable
   ```

   It installs `tollfree.service` and the daily smoke test (`tollfree-smoke.service` and `.timer`) as system units that run as you.
   They are system units because only those can be sandboxed here: the service sees an empty home folder except for the repo, its config, its login folders and the CLIs' install folders.
   tollfree refuses to start if that sandbox is missing.
   The script finds every path on the host; none is written into the repo.

5. Check it: `systemctl status tollfree`, then `curl -H "x-api-key: <key>" http://127.0.0.1:8096/v1/models`.

To remove the units: `sudo deploy/uninstall.sh`. It leaves the config, the logins and the repo alone.

For a quick run without systemd (no sandbox): `.venv/bin/python -m tollfree --config <path>`.
To try it without cloning, `pipx install git+https://github.com/abhichandra21/tollfree` gives a `tollfree --config <path>` command; steps 2 and 3 still apply.

Logs go to the journal (`journalctl -u tollfree`). They hold request ids, models, timings, token counts and error types, never prompts, images, replies or keys.

## Testing

Offline tests replay recorded CLI output through fake `claude`, `codex` and `agy` executables, so they make no model calls, and need no CLI installed:

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
```

To test a separate checkout with this venv, set `PYTHONPATH=<checkout>/src`. The venv's editable install otherwise imports the main tree's code.

The live smoke test sends a few tiny requests per model through the running service: text, one image, a JSON schema, a `max_tokens: 5` call and an OpenAI-shape call, and on Claude it checks the upstream request count.

```sh
.venv/bin/python -m tollfree.smoke --config ~/.config/tollfree/config.yaml --model claude/haiku-5-5 --model codex/gpt-5.6-luna
```

The timer runs it daily at 10:00 America/Chicago.
When the timer's run fails, it is sent through Pushover if `~/.config/tollfree/pushover.env` holds `PUSHOVER_USER` and `PUSHOVER_TOKEN`.
The unit loads that file; a run by hand sends no alert unless those two variables are set in your shell.
Run it by hand after any CLI update. When a CLI's output format changes, re-record the offline fixtures from that version.

## Terms

tollfree is bring-your-own-subscription.
You install it, sign in to each CLI through the vendor's own login, and call it from your own programs on your own machine.
It only listens on loopback and takes one key, so it is not built to serve anyone else, and there is no hosted version.

What the vendors say, as of December 2026:

- **Anthropic.** The [Claude Code legal page](https://code.claude.com/docs/en/legal-and-compliance) allows "an end user signing in to the unmodified Claude Code binary with their own Claude subscription".
  It also says subscription logins are for "ordinary use of Claude Code", and that third parties may not "route requests through Free, Pro, Max, or Ultra plan credentials on behalf of their users".
  So use your own plan, for yourself.
- **OpenAI.** The [terms of use](https://openai.com/policies/terms-of-use/) forbid sharing your account and say you may not "automatically or programmatically extract data or Output".
  The Codex docs recommend API keys for automation such as CI.
  Nothing forbids calling codex from your own scripts on a ChatGPT plan, and nothing explicitly allows it either.
- **Google.** See [agy](#agy).

Vendors can change their terms and act on an account without notice.
Read them yourself; this section is not legal advice.

## agy

agy is on hold.
Google's Antigravity terms allow running the CLI headless and calling it from another tool, but section 6(b) forbids using it as a "raw model proxy", which is not defined.
Until Google answers whether tollfree falls under that, tollfree makes no agy calls: the provider is built and tested offline, it is not registered in `__main__.py`, and its models are commented out in `config.example.yaml`.

To turn it on once Google has answered:

1. Re-record the agy fixtures with the final command, by running agy directly (outside Threshold's ingest windows).
2. Register the agy provider in `__main__.py` and add the chosen `agy/` models to the host's config.
3. Make one live agy call through tollfree under the service's sandbox.
4. Add an agy model to the smoke unit's `--model` list and run the smoke test.

## Known limits

- codex reports no model name, no plan usage and no refusals, so it has no model check and no usage cutoff. Its own connection retries cannot be turned off. ChatGPT also rate-limited it after about 20 quick calls.
- The usage cutoff state and `/health`'s last success and last error are kept in memory; a restart clears them.
- While the cutoff blocks, the one request every 5 minutes that takes a fresh reading is a real call and counts against the plan, even when the plan is still over the cutoff. A plan reset by hand is seen on the next such request, up to 5 minutes later, not at once. Claude has no usage command, so there is no reading without a call (agy has `agy usage --json`).
- The subscription login check runs before a provider's first call and its good answer is kept until restart, so a login changed after that goes unseen by the check (`/v1/models` and `/health` still read it live).
- One request runs per provider at a time by default, and a request that waits more than 60 seconds gets 503 `busy`. Long calls (Streamline's weekly build asks for up to 26,000 output tokens) will push parallel callers past that; raise `queue_timeout_s` or `max_concurrent` for batch jobs.
- With `max_concurrent` above 1, the usage cutoff keeps the reading that arrived last. A slower call's older, lower reading can then lift a cutoff that a newer reading set, until the next call's reading sets it again.
- Do not list `off` in a codex model's `thinking`. codex would serve a thinking-off request at `default_thinking` without listing `thinking` in `tollfree-ignored`. The example config leaves it out.
- Claude's error outputs in the offline fixtures are built from the recorded format, not all observed live. So are its logged-out, API-key and cloud `claude auth status` outputs; only the claude.ai login was recorded.

## License

MIT. See [LICENSE](LICENSE).
