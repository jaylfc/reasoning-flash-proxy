# reasoning-flash-proxy

A tiny, zero-dependency OpenAI-compatible proxy that makes **StepFun** reasoning
models (and other reasoning models) work cleanly with streaming agent clients.

If you've pointed a tool like an OpenAI-compatible agent at `stepfun/step-3.7-flash`
and got **blank replies**, **502s**, or an agent that **loops forever**, this fixes it.

```
your client  ──▶  reasoning-flash-proxy ──▶  any OpenAI-compatible upstream
(OpenAI API)        (localhost:8765)         (OpenRouter, a gateway, vLLM…)
```

One file. Python 3.8+. No `pip install`. No framework.

---

## The problem

Reasoning models like StepFun Flash don't behave like a vanilla chat model, and
naive OpenAI clients break on three things:

1. **Empty replies.** The model puts its answer in a `reasoning` /
   `reasoning_details` field and leaves `content` empty. Clients that read
   `content` show a blank message.
2. **SSE keep-alive comments.** Some gateways prepend comment lines (e.g.
   `: KILO PROCESSING`) before the response body. A client that expects clean
   JSON throws `Expecting value: line 1 column 1 (char 0)` → 502.
3. **Streaming mismatch.** Many agents call the API with `stream: true` and
   expect `text/event-stream` back. A proxy that returns one JSON blob makes the
   streaming parser read **zero** tokens → "empty response".

## What it does

- ✅ **Maps reasoning → content** so you never get a blank reply (handles
  `reasoning`, `reasoning_content`, and the `reasoning_details[]` array).
- ✅ **Tolerates SSE keep-alive comments** and aggregates streamed bodies on the
  non-streaming path.
- ✅ **Real streaming passthrough** — speaks faithful `text/event-stream` to
  streaming clients, with a safety net that synthesises content from reasoning
  if a turn finishes with reasoning but no visible content.
- ✅ **Preserves tool calls** — empty content alongside `tool_calls` is left
  intact (that's the correct shape).
- ⚙️ **Optional force-English** instruction (StepFun can default to Chinese).
- ⚙️ **Optional operating guide** — injects a short "take small, clean steps"
  system message for small/free models so agents stop flailing with dozens of
  tool calls per turn.

Works with any OpenAI-compatible upstream. Tuned for StepFun Flash, but the
reasoning→content fix helps DeepSeek, Kimi, GLM, Gemma-via-Ollama, and similar.

---

## Quick start

**Requirements:** Python 3.8+ (standard library only).

```bash
git clone https://github.com/jaylfc/reasoning-flash-proxy.git
cd reasoning-flash-proxy

# Point it at any OpenAI-compatible upstream + your key
UPSTREAM_URL="https://openrouter.ai/api/v1" \
API_KEY="sk-or-..." \
python3 reasoning_flash_proxy.py 8765
```

You should see:

```
reasoning-flash-proxy on 127.0.0.1:8765 -> https://openrouter.ai/api/v1
```

Then point your client's base URL at the proxy:

```
base_url = http://localhost:8765
model    = stepfun/step-3.7-flash:free
```

Test it:

```bash
curl http://localhost:8765/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"stepfun/step-3.7-flash:free",
       "messages":[{"role":"user","content":"Reply with exactly: PONG"}]}'
```

> The proxy forwards `API_KEY` upstream, so your client doesn't need its own key
> (it can send any placeholder). Bind stays on `127.0.0.1` by default.

---

## Configuration

All via environment variables:

| Variable | Default | Description |
|---|---|---|
| `UPSTREAM_URL` | — (**required**) | OpenAI-compatible base, e.g. `https://openrouter.ai/api/v1` |
| `API_KEY` | _(none)_ | Bearer token forwarded upstream |
| `HOST` | `127.0.0.1` | Bind host |
| `PORT` | `8765` | Bind port (also positional arg 1) |
| `TIMEOUT` | `120` | Upstream timeout (seconds) |
| `FORCE_ENGLISH` | `0` | `1` injects an English-only system instruction |
| `LEAN_MODEL_MARKERS` | `step-3.7-flash,step-3.5-flash` | Model-id substrings that get the operating guide; empty disables it |
| `OPERATING_GUIDE_PATH` | `operating-guide.md` | File with the guide text (see below) |
| `STRIP_MODEL_PREFIX` | _(none)_ | Strip a model-id prefix, e.g. `kilo/` |

### Operating guide

For small/free models, the proxy can inject a short system message that keeps
agents taking small, clean steps. It reads the text between the
`<!-- PROXY-INJECT-START -->` / `<!-- PROXY-INJECT-END -->` markers in
[`operating-guide.md`](operating-guide.md) (or the whole file if there are no
markers). Edit that file and restart the proxy to change it. Set
`LEAN_MODEL_MARKERS=` (empty) to turn it off.

---

## Examples

**OpenRouter:**

```bash
UPSTREAM_URL="https://openrouter.ai/api/v1" API_KEY="sk-or-..." \
  python3 reasoning_flash_proxy.py 8765
```

**A gateway that uses keep-alive comments and a `kilo/` model prefix:**

```bash
UPSTREAM_URL="https://example-gateway/api/gateway" API_KEY="..." \
STRIP_MODEL_PREFIX="kilo/" FORCE_ENGLISH=1 \
  python3 reasoning_flash_proxy.py 8765
```

**Disable the operating guide, just fix reasoning/streaming:**

```bash
UPSTREAM_URL="https://openrouter.ai/api/v1" API_KEY="sk-or-..." LEAN_MODEL_MARKERS="" \
  python3 reasoning_flash_proxy.py 8765
```

---

## How it works

- **Non-streaming requests** → forwards upstream, parses the body (plain JSON,
  keep-alive-prefixed JSON, or a full SSE stream), and copies reasoning into an
  empty `content`. Retries once on a transient empty body.
- **Streaming requests** (`stream: true`) → opens the upstream SSE and pipes it
  back as `text/event-stream`, passing comments/blanks/data/`[DONE]` through
  untouched, and synthesising a content delta from reasoning only if a choice
  finishes with reasoning but no content and no tool call.
- **Endpoints:** `POST /chat/completions`, `GET /health` (and `GET` passthrough
  for other paths like `/models`).

---

## Tests

```bash
python3 test_proxy.py
```

No dependencies; covers reasoning extraction, keep-alive parsing, SSE
aggregation, tool-call preservation, streaming passthrough/synthesis, and
operating-guide injection.

---

## Run it in the background

A minimal `run.sh` is included that reads config from a local `.env`
(copy `.env.example` to `.env`). For always-on, wrap it in a systemd unit,
a launchd plist, `tmux`, or `nohup` — it's just a long-running Python process.

## License

[MIT](LICENSE) © jaylfc
