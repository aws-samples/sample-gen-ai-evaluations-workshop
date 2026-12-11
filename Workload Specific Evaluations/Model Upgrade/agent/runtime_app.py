"""AgentCore Runtime entry point for the travel agent under test.

One Runtime session = one scenario conversation. Each session runs in its own microVM,
so the mock booking state of one conversation never leaks into another. The caller
(live_run.py) plays the user and sends one turn per invocation:

    first turn  {"action": "start", "model": "bedrock/us.openai.gpt-6-luna",
                 "editable_prompt": "...", "initial_state": {...}, "today": "2026-11-30",
                 "gateway_url": "https://<id>.gateway.bedrock-agentcore.<region>.amazonaws.com/inference/v1",
                 "message": "<the scenario's opening message>"}
    next turns  {"action": "turn", "message": "<the simulated user's reply>"}

Each call returns the agent's reply, the tool calls it made in that turn, and the
running token usage. The agent's traces go to CloudWatch (AgentCore Observability), where
the caller's AgentCore evaluators read and score each session afterwards. Model calls go
through the AgentCore Gateway, signed with the Runtime's execution role.
"""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict

from bedrock_agentcore.runtime import BedrockAgentCoreApp

import travel_agent as ta
from gateway_client import gateway_model
from payload import validate

app = BedrockAgentCoreApp()
REGION = os.environ.get("AWS_REGION", "us-east-1")
MAX_SESSIONS = 32

_sessions: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()


def _tool_calls(messages: list, start: int) -> list[dict]:
    """Tool calls (name, input, result) in messages[start:], in order."""
    calls, by_id = [], {}
    for message in messages[start:]:
        for block in message.get("content", []):
            if "toolUse" in block:
                use = block["toolUse"]
                call = {"name": use.get("name"), "input": use.get("input"), "result": None}
                by_id[use.get("toolUseId")] = call
                calls.append(call)
            elif "toolResult" in block:
                result = block["toolResult"]
                text = " ".join(c.get("text", "") for c in result.get("content", []) if isinstance(c, dict))
                if result.get("toolUseId") in by_id:
                    by_id[result["toolUseId"]]["result"] = text
    return calls


def _start(session_id: str, payload: dict) -> dict:
    ta.load_state(payload.get("initial_state"))
    system_prompt = ta.compose_system_prompt(payload["editable_prompt"])
    if payload.get("today"):
        system_prompt += f"\n\nToday's date is {payload['today']}."
    model = gateway_model(payload["model"], REGION, base_url=payload.get("gateway_url"))
    session = {"agent": ta.build_agent(system_prompt, model, session_id)}
    with _lock:
        _sessions[session_id] = session
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
    return session


@app.entrypoint
def invoke(payload, context):
    problem = validate(payload, REGION)
    if problem:
        return {"error": problem}
    session_id = getattr(context, "session_id", None) or payload.get("session_id") or "local"
    if payload.get("action") == "start":
        session = _start(session_id, payload)
    else:
        with _lock:
            session = _sessions.get(session_id)
        if session is None:
            return {"error": "Unknown session: send an 'action': 'start' turn first."}
    agent = session["agent"]
    before = len(agent.messages)
    started = time.time()
    try:
        result = agent(payload["message"])
    except Exception as error:  # reported to the caller, which counts the conversation as failed
        return {"error": f"{type(error).__name__}: {error}"}
    return {
        "reply": str(result),
        "tool_calls": _tool_calls(agent.messages, before),
        "latency_s": round(time.time() - started, 3),
        "usage": dict(result.metrics.accumulated_usage),
        "bookings": ta.bookings,
    }


if __name__ == "__main__":
    app.run()
