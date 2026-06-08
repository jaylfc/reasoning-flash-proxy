#!/usr/bin/env python3
"""Reasoning Flash Proxy — a tiny OpenAI-compatible proxy that makes StepFun
(and other reasoning models) work cleanly with streaming agent clients.

It sits between your client (anything that speaks the OpenAI
`/chat/completions` API) and any OpenAI-compatible upstream, and fixes the
three things that break reasoning models like `stepfun/step-3.7-flash`:

  1. Empty replies — these models often return the text in `reasoning` /
     `reasoning_details` with an empty `content`. The proxy copies reasoning
     into `content` (non-stream) or synthesises a content delta (stream) so
     clients that read `content` never see a blank answer.
  2. SSE keep-alive comments — some gateways prepend comment lines (e.g.
     ": KILO PROCESSING") before the JSON body, which naive clients choke on.
     The proxy tolerates and passes these through.
  3. Streaming — it speaks real `text/event-stream` back to streaming clients
     (faithful passthrough), instead of collapsing the stream to one blob.

Optional, off by default unless configured:
  - Force-English system instruction (StepFun can default to Chinese).
  - A per-turn "operating guide" system message for small/free models so they
    take small, clean steps instead of flailing with many tool calls.

Zero dependencies — Python 3.8+ standard library only.

Configuration (environment variables):
  UPSTREAM_URL          (required) OpenAI-compatible base, e.g.
                        https://openrouter.ai/api/v1
  API_KEY               (optional) Bearer token forwarded upstream.
  HOST                  Bind host (default 127.0.0.1).
  PORT                  Bind port (default 8765; also positional arg 1).
  TIMEOUT               Upstream timeout seconds (default 120).
  FORCE_ENGLISH         "1" to inject an English-only instruction (default 0).
  LEAN_MODEL_MARKERS    Comma-separated model-id substrings that receive the
                        operating guide (default "step-3.7-flash,step-3.5-flash").
                        Empty disables the operating-guide injection.
  OPERATING_GUIDE_PATH  File with the guide text. If it contains
                        <!-- PROXY-INJECT-START --> / <!-- PROXY-INJECT-END -->
                        markers, only the text between them is used; otherwise
                        the whole file. Defaults to operating-guide.md next to
                        this script.
  STRIP_MODEL_PREFIX    Optional model-id prefix to strip, e.g. "kilo/".

Usage:
  UPSTREAM_URL=https://openrouter.ai/api/v1 API_KEY=sk-... \\
      python3 reasoning_flash_proxy.py 8765
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json, os, urllib.request, urllib.error, sys, time

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("PORT", "8765"))
UPSTREAM = os.environ.get("UPSTREAM_URL", "").rstrip("/")
API_KEY = os.environ.get("API_KEY", "")
TIMEOUT = int(os.environ.get("TIMEOUT", "120"))
FORCE_ENGLISH = os.environ.get("FORCE_ENGLISH", "0").strip().lower() in ("1", "true", "yes", "on")
STRIP_MODEL_PREFIX = os.environ.get("STRIP_MODEL_PREFIX", "")
LEAN_MODEL_MARKERS = tuple(
    m.strip() for m in os.environ.get(
        "LEAN_MODEL_MARKERS", "step-3.7-flash,step-3.5-flash"
    ).split(",") if m.strip()
)

# Injected when FORCE_ENGLISH is on (StepFun can default to Chinese output).
ENGLISH_INSTRUCTION = (
    "IMPORTANT: You MUST respond entirely in English. "
    "Reasoning, analysis, and final output must all be in English. "
    "Never use Chinese, Japanese, Korean, or any other non-Latin script. "
    "This is a strict requirement."
)

# Fallback operating guide if OPERATING_GUIDE_PATH is missing/empty.
OPERATING_GUIDE_FALLBACK = (
    "OPERATING MODE: Work in small, clean steps. Make ONE tool call per turn "
    "(two at most), then read the result before the next. Keep shell commands "
    "simple and single-purpose — avoid nested quotes, heredocs, and long inline "
    "eval; if a command is complex or multi-line, write it to a script file first, "
    "then run it, and balance every quote and bracket. Think briefly, then act. "
    "Once you have the answer, give a clear, plain final reply and STOP — do not "
    "re-run commands to double-check."
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OPERATING_GUIDE_PATH = os.path.expanduser(
    os.environ.get("OPERATING_GUIDE_PATH", os.path.join(_SCRIPT_DIR, "operating-guide.md"))
)
_INJECT_START = "<!-- PROXY-INJECT-START -->"
_INJECT_END = "<!-- PROXY-INJECT-END -->"


def extract_guide(text):
    """Return the text between the PROXY-INJECT markers, or the whole stripped
    text if no markers are present, or "" if empty."""
    start = text.find(_INJECT_START)
    end = text.find(_INJECT_END)
    if start != -1 and end != -1 and end > start:
        return text[start + len(_INJECT_START):end].strip()
    return text.strip()


def load_operating_guide():
    """Load the operating guide from OPERATING_GUIDE_PATH, falling back to the
    built-in text if the file is missing or empty."""
    try:
        with open(OPERATING_GUIDE_PATH, encoding="utf-8") as f:
            guide = extract_guide(f.read())
        if guide:
            return guide
    except OSError:
        pass
    return OPERATING_GUIDE_FALLBACK


OPERATING_GUIDE = load_operating_guide()


def extract_reasoning(msg):
    """Pull the model's reasoning text out of whatever field carries it.

    Reasoning models vary: some populate ``reasoning``, some
    ``reasoning_content``, and some leave both empty and put the text only in
    the ``reasoning_details`` array (``[{type, text, ...}]``). Mapping this
    into ``content`` is what prevents clients from seeing an empty reply.
    """
    for key in ("reasoning", "reasoning_content"):
        val = msg.get(key)
        if val and val.strip():
            return val
    extra = msg.get("model_extra") or {}
    for key in ("reasoning", "reasoning_content"):
        val = extra.get(key)
        if val and val.strip():
            return val
    details = msg.get("reasoning_details") or extra.get("reasoning_details")
    if isinstance(details, list):
        text = "".join(
            d.get("text", "") for d in details
            if isinstance(d, dict) and d.get("text")
        )
        if text.strip():
            return text
    return ""


def inject_operating_guide(body):
    """Prepend the operating guide for models whose id matches a lean marker.

    Idempotent — won't double-insert if the guide is already present. No-op if
    LEAN_MODEL_MARKERS is empty.
    """
    if not LEAN_MODEL_MARKERS:
        return body
    if not any(marker in body.get("model", "") for marker in LEAN_MODEL_MARKERS):
        return body
    messages = body.get("messages", [])
    for m in messages:
        if m.get("role") == "system" and "OPERATING MODE:" in (m.get("content") or ""):
            return body
    messages.insert(0, {"role": "system", "content": OPERATING_GUIDE})
    body["messages"] = messages
    return body


def normalize_model_id(body):
    """Strip a configured model-id prefix (e.g. "kilo/") if present."""
    if not STRIP_MODEL_PREFIX:
        return body
    model = body.get("model", "")
    if model.startswith(STRIP_MODEL_PREFIX):
        body["model"] = model[len(STRIP_MODEL_PREFIX):]
    return body


def inject_english_instruction(body):
    """Prepend the English-only instruction if FORCE_ENGLISH is on."""
    if not FORCE_ENGLISH:
        return body
    messages = body.get("messages", [])
    for m in messages:
        if m.get("role") == "system" and "respond entirely in English" in (m.get("content") or ""):
            return body
    messages.insert(0, {"role": "system", "content": ENGLISH_INSTRUCTION})
    body["messages"] = messages
    return body


def _aggregate_sse(data_payloads):
    """Aggregate OpenAI streaming chunk deltas into a single chat.completion object."""
    base = None
    choices = {}  # index -> assembled choice
    for payload in data_payloads:
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if base is None:
            base = {k: chunk.get(k) for k in ("id", "created", "model", "provider", "system_fingerprint")}
        for ch in chunk.get("choices", []):
            idx = ch.get("index", 0)
            cur = choices.setdefault(idx, {
                "index": idx, "finish_reason": None,
                "message": {"role": "assistant", "content": "", "reasoning": ""},
            })
            if ch.get("finish_reason") is not None:
                cur["finish_reason"] = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("role"):
                cur["message"]["role"] = delta["role"]
            for field in ("content", "reasoning", "reasoning_content"):
                if delta.get(field):
                    key = "reasoning" if field == "reasoning_content" else field
                    cur["message"][key] = (cur["message"].get(key) or "") + delta[field]
            for d in delta.get("reasoning_details") or []:
                if isinstance(d, dict) and d.get("text"):
                    cur["message"]["reasoning"] = (cur["message"].get("reasoning") or "") + d["text"]
            for tc in delta.get("tool_calls", []) or []:
                tcs = cur["message"].setdefault("tool_calls", [])
                tidx = tc.get("index", len(tcs))
                while len(tcs) <= tidx:
                    tcs.append({"id": None, "type": "function",
                                "function": {"name": "", "arguments": ""}})
                slot = tcs[tidx]
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] = (slot["function"].get("name") or "") + fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] = (slot["function"].get("arguments") or "") + fn["arguments"]
    if base is None or not choices:
        raise ValueError("SSE stream contained no parseable chunks")
    out = {k: v for k, v in base.items() if v is not None}
    out["object"] = "chat.completion"
    out["choices"] = [choices[i] for i in sorted(choices)]
    for c in out["choices"]:
        if not (c["message"].get("reasoning") or "").strip():
            c["message"].pop("reasoning", None)
    return out


def _delta_reasoning_text(delta):
    """Reasoning text carried by a single streaming delta, wherever it lives."""
    for key in ("reasoning", "reasoning_content"):
        v = delta.get(key)
        if v:
            return v
    details = delta.get("reasoning_details")
    if isinstance(details, list):
        return "".join(d.get("text", "") for d in details
                       if isinstance(d, dict) and d.get("text"))
    return ""


def stream_transform(lines):
    """Transform an upstream SSE line iterator into the client SSE stream.

    Passes every upstream line through faithfully (comments like
    ": KILO PROCESSING", blank separators, data chunks, and [DONE]) and, as a
    safety net, synthesises a content delta from accumulated reasoning if a
    choice finishes having produced reasoning but never any visible content
    (and isn't a tool call) — the reasoning-only case that would otherwise
    reach the client as empty content.
    """
    content_seen, tool_seen, reasoning_buf = {}, {}, {}
    for line in lines:
        s = line.strip()
        if not s.startswith("data:"):
            yield line  # comment / blank separator — pass through
            continue
        payload = s[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            yield line
            continue
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            yield line  # unparseable — don't drop it
            continue
        for ch in chunk.get("choices", []):
            idx = ch.get("index", 0)
            delta = ch.get("delta") or {}
            if (delta.get("content") or "").strip():
                content_seen[idx] = True
            if delta.get("tool_calls"):
                tool_seen[idx] = True
            r = _delta_reasoning_text(delta)
            if r:
                reasoning_buf[idx] = reasoning_buf.get(idx, "") + r
            if (ch.get("finish_reason") and not content_seen.get(idx)
                    and not tool_seen.get(idx)
                    and reasoning_buf.get(idx, "").strip()):
                synth = {k: chunk[k] for k in ("id", "object", "created", "model")
                         if k in chunk}
                synth["choices"] = [{
                    "index": idx,
                    "delta": {"content": reasoning_buf[idx].strip()},
                    "finish_reason": None,
                }]
                content_seen[idx] = True
                yield "data: " + json.dumps(synth) + "\n\n"
        yield line


def parse_upstream_response(raw_bytes):
    """Parse a non-streaming upstream response into a single chat.completion dict.

    Handles three shapes:
      1. A clean JSON object (fast path).
      2. SSE keep-alive comment lines prefixed before a single JSON object.
      3. A full SSE stream of chat.completion.chunk deltas.
    Raises ValueError on an empty / comment-only body so the caller can retry.
    """
    text = raw_bytes.decode("utf-8", "replace").strip()
    if not text:
        raise ValueError("upstream returned an empty body")

    if text[0] in "{[":
        return json.loads(text)

    data_payloads = []
    leftover = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(":"):
            continue
        if s.startswith("data:"):
            payload = s[len("data:"):].strip()
            if payload and payload != "[DONE]":
                data_payloads.append(payload)
        else:
            leftover.append(line)

    if data_payloads:
        return _aggregate_sse(data_payloads)

    rest = "\n".join(leftover).strip()
    if rest[:1] in ("{", "["):
        return json.loads(rest)

    raise ValueError("upstream returned no JSON payload (keep-alive only)")


def fetch_upstream(body):
    """POST to the upstream, retrying once on a transient empty body."""
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    data = json.dumps(body).encode()

    last_err = None
    for attempt in range(2):
        req = urllib.request.Request(f"{UPSTREAM}/chat/completions", data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read()
        try:
            return parse_upstream_response(raw)
        except ValueError as e:
            last_err = e
            if attempt == 0:
                time.sleep(0.5)
                continue
            raise
    raise last_err


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))

        body = normalize_model_id(body)
        body = inject_english_instruction(body)
        body = inject_operating_guide(body)

        if body.get("stream"):
            self._handle_stream(body)
            return

        try:
            raw = fetch_upstream(body)
        except urllib.error.HTTPError as e:
            self._respond(e.code, e.read().decode())
            return
        except Exception as e:
            self._respond(502, json.dumps({"error": str(e)}))
            return

        # If content is empty but reasoning has text, copy it. Skip when the
        # model is calling tools — empty content + tool_calls is correct.
        for c in raw.get("choices", []):
            msg = c.get("message", {})
            content = (msg.get("content") or "").strip()
            if content or msg.get("tool_calls"):
                continue
            reasoning = extract_reasoning(msg)
            if reasoning.strip():
                msg["content"] = reasoning.strip()
                msg["reasoning"] = reasoning.strip()

        self._respond(200, json.dumps(raw))

    def _handle_stream(self, body):
        """Proxy a streaming (SSE) completion through to the client."""
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if API_KEY:
            headers["Authorization"] = f"Bearer {API_KEY}"
        req = urllib.request.Request(
            f"{UPSTREAM}/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
        )
        try:
            resp = urllib.request.urlopen(req, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            self._respond(e.code, e.read().decode())
            return
        except Exception as e:
            self._respond(502, json.dumps({"error": str(e)}))
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def line_iter():
            for raw in resp:
                yield raw.decode("utf-8", "replace")

        try:
            for out in stream_transform(line_iter()):
                self.wfile.write(out.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # client hung up mid-stream
        finally:
            resp.close()

    def do_GET(self):
        if self.path in ("/health", "/", "/healthz"):
            self._respond(200, '{"status":"ok","proxy":true}')
            return
        if not UPSTREAM:
            self._respond(200, '{"status":"ok","proxy":true}')
            return
        try:
            with urllib.request.urlopen(f"{UPSTREAM}{self.path}", timeout=TIMEOUT) as resp:
                self._respond(200, resp.read().decode())
        except urllib.error.HTTPError as e:
            self._respond(e.code, e.read().decode())
        except Exception as e:
            self._respond(502, json.dumps({"error": str(e)}))

    def _respond(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[proxy] {fmt % args}\n")


def main():
    if not UPSTREAM:
        sys.stderr.write("error: set UPSTREAM_URL (and usually API_KEY)\n")
        sys.exit(1)
    sys.stderr.write(f"reasoning-flash-proxy on {HOST}:{PORT} -> {UPSTREAM}\n")
    HTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
