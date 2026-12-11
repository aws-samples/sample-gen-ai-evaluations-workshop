"""Send one turn's OpenTelemetry spans and log records to CloudWatch, in the shape the evaluators read.

The default agent's framework exports an `invoke_agent` span per turn, an `execute_tool <name>` span per
tool call, and one log record per span with the messages. The collector in live_run.py and the four
AgentCore evaluators read exactly that, so the alternative harness's app writes the same records itself
after each turn. They reach CloudWatch because the Runtime starts the app through `opentelemetry-instrument`
(the entry point in agent_alt/deploy.py), which sets up the exporters. Without it the OpenTelemetry API
does nothing and the evaluators find no spans.

Call emit_turn() inside the invocation, so the spans are children of the Runtime's own request span.
"""
from __future__ import annotations

import json
import uuid

from opentelemetry import trace
from opentelemetry._logs import get_logger

SCOPE = "strands.telemetry.tracer"   # the scope name the collector's records carry; kept identical
AGENT_NAME = "TravelAgentAlt"
_tracer = trace.get_tracer(SCOPE)
_logger = get_logger(SCOPE)


def _text(text: str) -> dict:
    return {"content": json.dumps([{"text": text}])}


def _log(body: dict, session_id: str) -> None:
    _logger.emit(body=body, event_name=SCOPE, attributes={"event.name": SCOPE, "session.id": session_id})


def emit_turn(session_id: str, system_prompt: str, model: str, user: str, reply: str, tool_calls: list[dict],
              started: float, ended: float) -> None:
    """tool_calls: [{name, input, result, started, ended}] as Session.run returns them (times in seconds)."""
    common = {"gen_ai.conversation.id": session_id, "session.id": session_id, "gen_ai.provider.name": "agent_alt",
              "gen_ai.system": "agent_alt", "PlatformType": "AWS::BedrockAgentCore", "gen_ai.request.model": model}
    agent = _tracer.start_as_current_span(
        f"invoke_agent {AGENT_NAME}", start_time=int(started * 1e9), end_on_exit=False,
        attributes={**common, "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": AGENT_NAME,
                    "gen_ai.agent.tools": json.dumps(sorted({c["name"] for c in tool_calls}))})
    with agent as root:
        for call in tool_calls:
            call_id = "call_" + uuid.uuid4().hex[:24]
            span = _tracer.start_span(
                f"execute_tool {call['name']}", start_time=int(call["started"] * 1e9),
                attributes={**common, "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": call["name"],
                            "gen_ai.tool.call.id": call_id, "gen_ai.tool.status": "success"})
            with trace.use_span(span, end_on_exit=False):   # the log record carries this span's ids
                _log({"input": {"messages": [{"role": "tool", "content": {
                          "role": "tool", "content": json.dumps(call.get("input") or {}), "id": call_id}}]},
                      "output": {"messages": [{"role": "assistant", "content": {
                          "message": json.dumps([{"text": str(call.get("result"))}]), "id": call_id}}]}}, session_id)
            span.end(end_time=int(call["ended"] * 1e9))
        _log({"input": {"messages": [{"role": "system", "content": _text(system_prompt)},
                                     {"role": "user", "content": _text(user)}]},
              "output": {"messages": [{"role": "assistant", "content": {"message": reply, "finish_reason": "end_turn"}}]}},
             session_id)
        root.end(end_time=int(ended * 1e9))
