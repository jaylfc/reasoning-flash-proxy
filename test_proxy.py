#!/usr/bin/env python3
"""Tests for reasoning-flash-proxy. Run: python3 test_proxy.py"""
import json
import importlib.util
import os

# Make the operating-guide injection deterministic for tests.
os.environ.setdefault("LEAN_MODEL_MARKERS", "step-3.7-flash,step-3.5-flash")
os.environ.setdefault("FORCE_ENGLISH", "0")

_spec = importlib.util.spec_from_file_location(
    "proxy", os.path.join(os.path.dirname(__file__), "reasoning_flash_proxy.py")
)
proxy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(proxy)

parse = proxy.parse_upstream_response
stream_transform = proxy.stream_transform


def _completion(content="hello", reasoning="because"):
    return {"id": "gen-1", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content,
                                     "reasoning": reasoning}}]}


# ── parse_upstream_response ──────────────────────────────────────────────
def test_plain_json():
    assert parse(json.dumps(_completion()).encode())["choices"][0]["message"]["content"] == "hello"


def test_keepalive_prefixed_json():
    body = (": KILO PROCESSING\n\n: KILO PROCESSING\n\n" + json.dumps(_completion())).encode()
    assert parse(body)["choices"][0]["message"]["content"] == "hello"


def test_full_sse_stream_aggregates():
    chunks = [
        ": KILO PROCESSING", "",
        'data: {"id":"g","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Hel","reasoning":"th"}}]}', "",
        'data: {"id":"g","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"lo","reasoning":"ink"},"finish_reason":"stop"}]}', "",
        "data: [DONE]", "",
    ]
    out = parse(("\n".join(chunks)).encode())
    msg = out["choices"][0]["message"]
    assert msg["content"] == "Hello" and msg["reasoning"] == "think"
    assert out["choices"][0]["finish_reason"] == "stop"


def test_sse_tool_call_aggregates():
    chunks = [
        'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"calc","arguments":"{\\"x\\":"}}]}}]}',
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"5}"}}]},"finish_reason":"tool_calls"}]}',
        "data: [DONE]",
    ]
    out = parse(("\n".join(chunks)).encode())
    tc = out["choices"][0]["message"]["tool_calls"][0]
    assert tc["function"]["name"] == "calc" and tc["function"]["arguments"] == '{"x":5}'


def test_empty_body_raises():
    try:
        parse(b"")
    except ValueError:
        return
    raise AssertionError("empty body should raise")


def test_only_keepalive_raises():
    try:
        parse(b": KILO PROCESSING\n\n")
    except ValueError:
        return
    raise AssertionError("comment-only body should raise")


# ── reasoning extraction / normalization ─────────────────────────────────
def _normalize(raw):
    for c in raw.get("choices", []):
        msg = c.get("message", {})
        content = (msg.get("content") or "").strip()
        if content or msg.get("tool_calls"):
            continue
        reasoning = proxy.extract_reasoning(msg)
        if reasoning.strip():
            msg["content"] = reasoning.strip()
            msg["reasoning"] = reasoning.strip()
    return raw


def test_extract_reasoning_from_details_only():
    msg = {"content": "", "reasoning": None,
           "reasoning_details": [{"type": "reasoning.text", "text": "the answer is 42"}]}
    assert proxy.extract_reasoning(msg) == "the answer is 42"


def test_normalize_fills_content_from_details():
    raw = {"choices": [{"index": 0, "message": {"content": "", "reasoning": "",
            "reasoning_details": [{"type": "reasoning.text", "text": "Hello world"}]}}]}
    assert _normalize(raw)["choices"][0]["message"]["content"] == "Hello world"


def test_normalize_preserves_empty_content_with_tool_calls():
    raw = {"choices": [{"index": 0, "message": {"content": "", "reasoning": "thinking",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]}}]}
    out = _normalize(raw)
    assert out["choices"][0]["message"]["content"] == "" and out["choices"][0]["message"]["tool_calls"]


# ── streaming transform ──────────────────────────────────────────────────
def _sse(d):
    return "data: " + json.dumps(d) + "\n\n"


def test_stream_passthrough_with_content():
    lines = [": KILO PROCESSING\n", "\n",
             _sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Par"}}]}),
             _sse({"choices": [{"index": 0, "delta": {"content": "is"}, "finish_reason": "stop"}]}),
             "data: [DONE]\n\n"]
    out = "".join(stream_transform(iter(lines)))
    assert ": KILO PROCESSING" in out and '"content": "Par"' in out and "[DONE]" in out
    assert out.count('"delta"') == 2  # no synthetic delta when real content streamed


def test_stream_synthesizes_content_from_reasoning_only():
    lines = [_sse({"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning": "the "}}]}),
             _sse({"choices": [{"index": 0, "delta": {"reasoning": "answer"}, "finish_reason": "stop"}]}),
             "data: [DONE]\n\n"]
    assert '"content": "the answer"' in "".join(stream_transform(iter(lines)))


def test_stream_no_synthesis_for_tool_calls():
    lines = [_sse({"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning": "I will call a tool",
              "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
              "finish_reason": "tool_calls"}]}), "data: [DONE]\n\n"]
    assert '"content": "I will call a tool"' not in "".join(stream_transform(iter(lines)))


def test_stream_reasoning_details_synthesis():
    lines = [_sse({"choices": [{"index": 0, "delta": {"role": "assistant",
              "reasoning_details": [{"type": "reasoning.text", "text": "hi there"}]}, "finish_reason": "stop"}]}),
             "data: [DONE]\n\n"]
    assert '"content": "hi there"' in "".join(stream_transform(iter(lines)))


# ── operating-guide injection ────────────────────────────────────────────
def test_extract_guide_from_markers():
    text = "intro\n<!-- PROXY-INJECT-START -->\nOPERATING MODE: do the thing.\n<!-- PROXY-INJECT-END -->\noutro"
    assert proxy.extract_guide(text) == "OPERATING MODE: do the thing."


def test_extract_guide_no_markers_uses_whole():
    assert proxy.extract_guide("just text") == "just text"


def test_operating_guide_injected_for_lean_model():
    body = {"model": "stepfun/step-3.7-flash:free", "messages": [{"role": "user", "content": "hi"}]}
    out = proxy.inject_operating_guide(body)
    assert any("OPERATING MODE:" in m["content"] for m in out["messages"] if m["role"] == "system")


def test_operating_guide_idempotent():
    body = {"model": "stepfun/step-3.7-flash:free", "messages": [{"role": "user", "content": "hi"}]}
    proxy.inject_operating_guide(body)
    proxy.inject_operating_guide(body)
    assert sum("OPERATING MODE:" in (m.get("content") or "") for m in body["messages"]) == 1


def test_operating_guide_skipped_for_other_models():
    body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}
    out = proxy.inject_operating_guide(body)
    assert not any("OPERATING MODE:" in (m.get("content") or "") for m in out["messages"])


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                failures += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{'OK' if not failures else str(failures) + ' FAILED'}")
    raise SystemExit(1 if failures else 0)
