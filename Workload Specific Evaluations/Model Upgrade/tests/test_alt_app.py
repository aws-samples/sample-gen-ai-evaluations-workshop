"""agent_alt/alt_runtime_app.py against a local stand-in for the Gateway: the same request and answer contract as agent/runtime_app.py.

The conversation tests start the real harness process (from the installed `openai-codex` package), so they are
skipped when it is not installed; everything else here runs without it.
"""
import sys
import types
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MODULE / "agent"), str(MODULE / "agent_alt")]

pytest.importorskip("mcp")
pytest.importorskip("openai_codex")
import alt_runtime_app as alt  # noqa: E402
import runtime_app as default_app  # noqa: E402
from stub_responses import StubResponses  # noqa: E402

MODEL = "bedrock/us.openai.gpt-6-luna"
OPENING = {"bookings": {"FLT-0001": {"type": "flight", "flight": "AA101", "passenger": "A B", "route": "JFK -> LHR",
                                     "date": "2026-12-20", "status": "Confirmed"}}}
START = {"action": "start", "model": MODEL, "editable_prompt": "You are a travel assistant.", "today": "2026-12-01",
         "initial_state": OPENING, "message": "Please cancel my flight."}
CONTRACT = {"reply", "tool_calls", "latency_s", "usage", "bookings"}


def context(sid):
    return types.SimpleNamespace(session_id=sid)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from codex_cli_bin import bundled_codex_path
    monkeypatch.setattr(alt, "CODEX_BIN", str(bundled_codex_path()))
    yield
    for state in list(alt._sessions.values()):
        state["session"].close()
        state["relay"].close()
    alt._sessions.clear()


@pytest.mark.parametrize("payload, session_known", [
    (None, True), ({"action": "other"}, True), ({"action": "start", "model": MODEL}, True),
    ({"action": "turn", "message": "  "}, True), ({"action": "start", "model": MODEL, "editable_prompt": "p", "message": "m",
                                                  "gateway_url": "https://evil.example.com/inference/v1"}, True),
    ({"action": "turn", "message": "hello"}, False)])
def test_refuses_what_the_default_app_refuses_with_the_same_message(payload, session_known):
    assert alt.invoke(payload, context("s-1")) == default_app.invoke(payload, context("s-1"))


def test_a_start_without_a_gateway_url_is_an_error_not_a_stack_trace(monkeypatch):
    monkeypatch.delenv("MODEL_UPGRADE_GATEWAY_URL", raising=False)
    answer = alt.invoke(dict(START), context("s-2"))
    assert "gateway_url" in answer["error"]


def test_a_conversation_over_two_turns(monkeypatch):
    with StubResponses(tool_call=("mcp__travel", "cancel_booking", '{"booking_ref": "FLT-0001"}')) as stub:
        monkeypatch.setenv("MODEL_UPGRADE_GATEWAY_URL", stub.base_url)
        first = alt.invoke(dict(START), context("s-3"))
        second = alt.invoke({"action": "turn", "message": "Thanks."}, context("s-3"))
    assert "error" not in first, first
    assert CONTRACT <= set(first) and CONTRACT <= set(second)
    assert first["reply"] == "stub reply"
    assert [(c["name"], c["input"]) for c in first["tool_calls"]] == [("cancel_booking", {"booking_ref": "FLT-0001"})]
    assert first["tool_calls"][0]["result"] == "Booking FLT-0001 has been cancelled."
    assert first["bookings"]["FLT-0001"]["status"] == "Cancelled"
    assert second["tool_calls"] == [] and second["bookings"]["FLT-0001"]["status"] == "Cancelled"
    # token usage is a running total over the session: two model calls in turn 1, one in turn 2
    assert (first["usage"]["inputTokens"], first["usage"]["outputTokens"]) == (20, 10)
    assert (second["usage"]["inputTokens"], second["usage"]["outputTokens"]) == (30, 15)
    assert second["usage"]["totalTokens"] == 45
    assert first["setup_s"] is not None and second["setup_s"] is None
    # what the model was sent: the composed system prompt and the date, six tools, nothing else of ours
    request = stub.requests[0]["body"]
    sent = str(request)
    assert "You are a travel assistant." in sent and "Today's date is 2026-12-01." in sent and "Business rules" in sent
    assert request["model"] == MODEL and stub.requests[0]["headers"]["authorization"].startswith("AWS4-HMAC-SHA256")
    tool_names = {t["name"] for ns in request["tools"] if ns.get("namespace") == "mcp__travel" or ns.get("name") == "mcp__travel"
                  for t in ns.get("tools", [])}
    assert tool_names == {"search_flights", "search_hotels", "book_flight", "book_hotel", "get_bookings", "cancel_booking"}


def test_no_credentials_reach_the_harness_environment(monkeypatch):
    from session import clean_environment
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s3cret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "tok")
    monkeypatch.setenv("SOME_API_KEY", "k")
    env = clean_environment({"EVAL_TOKEN": "t"})
    assert not [k for k in env if k.startswith("AWS_") or "KEY" in k or k == "AWS_SESSION_TOKEN"] and env["EVAL_TOKEN"] == "t"


def test_answers_have_the_same_fields_as_the_default_app(monkeypatch):
    """The default app's answer keys, from a stand-in Strands agent, are the ones the alternative app must also return."""
    class FakeAgent:
        messages: list = []

        def __call__(self, message):
            return types.SimpleNamespace(metrics=types.SimpleNamespace(accumulated_usage={"inputTokens": 1, "outputTokens": 2}),
                                         __str__=lambda self: "reply")

    monkeypatch.setattr(default_app.ta, "build_agent", lambda *a: FakeAgent())
    monkeypatch.setattr(default_app, "gateway_model", lambda *a, **k: object())
    answer = default_app.invoke({k: v for k, v in START.items()}, context("s-4"))
    assert CONTRACT <= set(answer), answer
    default_app._sessions.clear()
