"""agent_alt/signing_relay.py: what it accepts, what it refuses, how it retries and signs. No AWS, no real model."""
import sys
from pathlib import Path

import httpx
import pytest

MODULE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MODULE / "agent"), str(MODULE / "agent_alt")]

from signing_relay import PATH, SigningRelay  # noqa: E402
from stub_responses import StubResponses  # noqa: E402

MODEL = "bedrock/us.openai.gpt-6-luna"


@pytest.fixture
def relay_for():
    made = []

    def make(upstream="http://127.0.0.1:9/inference/v1", **kw):
        kw.setdefault("retry_delays", (0, 0, 0))
        relay = SigningRelay(upstream, "us-east-1", MODEL, **kw)
        made.append(relay)
        return relay
    yield make
    for relay in made:
        relay.close()


def post(relay, body=None, *, token=True, path=PATH, content=None):
    headers = {"authorization": f"Bearer {relay.token}"} if token is True else ({"authorization": f"Bearer {token}"} if token else {})
    kwargs = {"content": content} if content is not None else {"json": body}
    return httpx.post(relay.url.removesuffix("/v1") + path, headers=headers, **kwargs)


def test_it_listens_on_loopback_only(relay_for):
    relay = relay_for()
    assert relay._server.server_address[0] == "127.0.0.1"
    assert len(relay.token) == 48 and relay.token != relay_for().token


@pytest.mark.parametrize("case, expected", [
    ("no token", 401), ("wrong token", 401), ("wrong path", 404), ("wrong model", 400), ("not an object", 400),
    ("not json", 400), ("too large", 413)])
def test_requests_that_are_refused_before_anything_is_sent(relay_for, case, expected):
    relay = relay_for(max_body=1000)
    sent = {
        "no token": lambda: post(relay, {"model": MODEL}, token=False),
        "wrong token": lambda: post(relay, {"model": MODEL}, token="nope"),
        "wrong path": lambda: post(relay, {"model": MODEL}, path="/v1/chat/completions"),
        "wrong model": lambda: post(relay, {"model": "other"}),
        "not an object": lambda: post(relay, content=b"[1]"),
        "not json": lambda: post(relay, content=b"{"),
        "too large": lambda: post(relay, content=b"x" * 2000),
    }[case]()
    assert sent.status_code == expected
    assert relay.calls == []          # nothing counted, nothing sent upstream


def test_only_post_is_served(relay_for):
    relay = relay_for()
    assert httpx.get(relay.url + "/responses").status_code == 501


def test_call_limit_per_session(relay_for):
    with StubResponses() as stub:
        relay = relay_for(stub.base_url, max_calls=2)
        assert [post(relay, {"model": MODEL, "stream": True}).status_code for _ in range(3)] == [200, 200, 429]
    assert len(stub.requests) == 2


def test_forwards_a_signed_request_and_reads_the_usage(relay_for):
    with StubResponses() as stub:
        relay = relay_for(stub.base_url)
        answer = post(relay, {"model": MODEL, "stream": True, "input": []})
    assert answer.status_code == 200 and "stub reply" in answer.text
    sent = stub.requests[0]
    assert sent["path"] == "/inference/v1/responses"
    assert sent["headers"]["authorization"].startswith("AWS4-HMAC-SHA256") and "bedrock-agentcore" in sent["headers"]["authorization"]
    assert relay.token not in str(sent["headers"])                 # the loopback token never goes upstream
    assert set(sent["headers"]) <= {"host", "content-type", "accept", "content-length", "user-agent", "accept-encoding",
                                    "connection", "x-amz-date", "authorization", "x-amz-security-token", "x-amz-content-sha256"}
    (call,) = relay.calls
    assert call["status"] == 200 and call["usage"] == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


def test_retries_a_brief_outage_then_succeeds(relay_for):
    with StubResponses(script=[503, 429]) as stub:
        relay = relay_for(stub.base_url)
        assert post(relay, {"model": MODEL, "stream": True}).status_code == 200
    assert len(stub.requests) == 3 and relay.calls[0]["retries"] == 2


def test_gives_up_after_a_few_retries_and_passes_the_error_on(relay_for):
    with StubResponses(script=[503] * 10) as stub:
        relay = relay_for(stub.base_url)
        answer = post(relay, {"model": MODEL, "stream": True})
    assert answer.status_code == 503 and len(stub.requests) == 4        # one try plus three retries
    assert "stub status 503" in relay.calls[0]["error"]


def test_a_client_error_is_not_retried(relay_for):
    with StubResponses(script=[400]) as stub:
        relay = relay_for(stub.base_url)
        assert post(relay, {"model": MODEL, "stream": True}).status_code == 400
    assert len(stub.requests) == 1


def test_redirects_are_refused(relay_for):
    with StubResponses(script=[302]) as stub:
        relay = relay_for(stub.base_url)
        answer = post(relay, {"model": MODEL, "stream": True})
    assert answer.status_code == 502 and len(stub.requests) == 1


def test_an_unreachable_gateway_ends_in_502(relay_for):
    relay = relay_for("http://127.0.0.1:9/inference/v1", retry_delays=(0,))
    assert post(relay, {"model": MODEL, "stream": True}).status_code == 502
    assert relay.calls[0]["retries"] == 1
