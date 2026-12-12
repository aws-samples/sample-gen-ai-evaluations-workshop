"""AgentCore Runtime entry point for the travel agent run by the alternative harness.

Same contract as agent/runtime_app.py, so live_run.run_conversation drives either runtime unchanged:

    first turn  {"action": "start", "model": "bedrock/us.openai.gpt-6-luna", "editable_prompt": "...",
                 "initial_state": {...}, "today": "2026-11-30", "gateway_url": "https://<id>.gateway...", "message": "..."}
    next turns  {"action": "turn", "message": "<the simulated user's reply>"}

and the same answer: `reply`, `tool_calls` (name, input, result), `latency_s`, running token `usage`, `bookings`.

One Runtime session = one scenario = one signing relay, one harness process and one tool-server process, kept
in `_sessions` between invocations. The first turn of a session also starts those processes, so it takes
several times longer than the first turn of the default agent (see agent_alt/README.md).
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

from bedrock_agentcore.runtime import BedrockAgentCoreApp

import travel_tools
from gateway_client import GATEWAY_URL_ENV
from payload import validate
from session import Session
from signing_relay import SigningRelay

HERE = Path(__file__).resolve().parent
REGION = os.environ.get("AWS_REGION", "us-east-1")
CODEX_BIN = os.environ.get("CODEX_BIN") or str(HERE / "codex_cli_bin" / "bin" / "codex")
MAX_SESSIONS = 8     # each holds two child processes; the oldest is closed when more are started
USAGE_KEYS = ("inputTokens", "outputTokens", "totalTokens")

app = BedrockAgentCoreApp()
_sessions: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()


def _emit(*args) -> None:
    """OpenTelemetry spans for the turn; skipped quietly if the module is missing (local runs)."""
    try:
        from otel_emit import emit_turn
        emit_turn(*args)
    except Exception as e:  # noqa: BLE001 - a telemetry problem must not fail the conversation
        print(f"telemetry not sent: {type(e).__name__}: {e}", flush=True)


def _start(session_id: str, payload: dict) -> dict:
    gateway_url = payload.get("gateway_url") or os.environ.get(GATEWAY_URL_ENV)
    if not gateway_url:
        raise ValueError("The first turn needs 'gateway_url' (or the environment variable " + GATEWAY_URL_ENV + ").")
    prompt = travel_tools.compose_system_prompt(payload["editable_prompt"])   # same prompt as the default agent
    if payload.get("today"):
        prompt += f"\n\nToday's date is {payload['today']}."
    started = time.time()
    relay = SigningRelay(gateway_url, REGION, payload["model"])
    try:
        session = Session(codex_bin=CODEX_BIN, relay_url=relay.url, relay_token=relay.token, model=payload["model"],
                          instructions=prompt, python=sys.executable, initial_state=payload.get("initial_state"),
                          workdir=f"/tmp/alt-{session_id[:16]}")
    except Exception:
        relay.close()
        raise
    state = {"relay": relay, "session": session, "prompt": prompt, "model": payload["model"], "session_id": session_id,
             "setup_s": round(time.time() - started, 2), "usage": dict.fromkeys(USAGE_KEYS, 0)}
    with _lock:
        _sessions[session_id] = state
        evicted = [_sessions.popitem(last=False)[1] for _ in range(max(0, len(_sessions) - MAX_SESSIONS))]
    for old in evicted:
        old["session"].close()
        old["relay"].close()
    return state


@app.entrypoint
def invoke(payload, context):
    problem = validate(payload, REGION)
    if problem:
        return {"error": problem}
    session_id = getattr(context, "session_id", None) or payload.get("session_id") or "local"
    try:
        if payload.get("action") == "start":
            state = _start(session_id, payload)
        else:
            with _lock:
                state = _sessions.get(session_id)
            if state is None:
                return {"error": "Unknown session: send an 'action': 'start' turn first."}
        calls_before = len(state["relay"].calls)
        turn = state["session"].run(payload["message"])
    except Exception as e:  # noqa: BLE001 - reported to the caller, which counts the conversation as failed
        return {"error": f"{type(e).__name__}: {e}"}
    _emit(state["session_id"], state["prompt"], state["model"], payload["message"], turn["reply"], turn["tool_calls"],
          turn["started"], turn["ended"])
    model_calls = state["relay"].calls[calls_before:]
    for call in model_calls:     # running total over the session, like the default app's accumulated usage
        usage = call.get("usage") or {}
        state["usage"]["inputTokens"] += usage.get("input_tokens", 0)
        state["usage"]["outputTokens"] += usage.get("output_tokens", 0)
    state["usage"]["totalTokens"] = state["usage"]["inputTokens"] + state["usage"]["outputTokens"]
    return {
        "reply": turn["reply"],
        "tool_calls": [{k: c[k] for k in ("name", "input", "result")} for c in turn["tool_calls"]],
        "latency_s": round(turn["ended"] - turn["started"], 3),
        "usage": dict(state["usage"]),
        "bookings": turn["bookings"],
        # diagnostics, not part of the shared contract
        "setup_s": state["setup_s"] if payload.get("action") == "start" else None,
        "model_calls": [{k: c.get(k) for k in ("status", "retries", "first_byte_s", "total_s", "request_id")} for c in model_calls],
    }


if __name__ == "__main__":
    app.run()
