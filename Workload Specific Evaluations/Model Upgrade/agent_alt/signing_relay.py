"""A loopback relay that signs the alternative harness's model calls and sends them to the Gateway.

The alternative harness (agent_alt/session.py) talks to an OpenAI-style `base_url` and can't sign AWS
requests, but the Gateway accepts only SigV4-signed ones (see agent/gateway_client.py). So each
session starts one relay inside the Runtime process. The harness is given the relay's loopback URL and
a random bearer token; the relay checks the request, signs it with the Runtime execution role's
credentials (the same `SigV4` auth hook the default agent uses) and streams the answer back.

What the relay checks before it signs anything:
  - it listens on 127.0.0.1 only, on an ephemeral port, and requires `Authorization: Bearer <token>`
    (a fresh random token per session, compared in constant time);
  - POST to /v1/responses and nothing else; body is a JSON object of at most MAX_BODY bytes whose
    `model` is the one this session was started with;
  - at most `max_calls` calls per session, a guard against a harness stuck in a loop (answer: 429).
What it does on the way out:
  - the upstream URL is fixed when the relay is created; redirects are refused, never followed;
  - 429, 5xx and connection errors are retried a few times with a short backoff, before any byte of
    the answer has been sent on, so a brief model-side hiccup does not end a conversation;
  - it forwards only `content-type` and `accept`, plus the signature headers.
It never logs request bodies, the token or credentials; each call is recorded as status, timings,
request id and token usage only.
"""
from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from gateway_client import SigV4

PATH = "/v1/responses"
MAX_BODY = 2_000_000
MAX_CALLS = 40
RETRY_DELAYS = (1.0, 2.0, 4.0)       # seconds before retry 1, 2, 3
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
USAGE_EVENTS = (b"response.completed", b"response.incomplete")


class SigningRelay:
    def __init__(self, gateway_base_url: str, region: str, model: str, *, max_calls: int = MAX_CALLS,
                 max_body: int = MAX_BODY, retry_delays: tuple = RETRY_DELAYS, boto_session=None):
        self.upstream = gateway_base_url.rstrip("/") + "/responses"
        self.model = model
        self.max_calls, self.max_body, self.retry_delays = max_calls, max_body, retry_delays
        self.token = secrets.token_hex(24)
        self.calls: list[dict] = []        # one record per request the harness made
        self._lock = threading.Lock()
        self._client = httpx.Client(auth=SigV4(region, boto_session), follow_redirects=False,
                                    timeout=httpx.Timeout(300, connect=10))
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):    # the default logs every request line to stderr
                pass

            def do_POST(self):
                relay._handle(self)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    # --- one request ---------------------------------------------------------------

    @staticmethod
    def _reply(handler, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "relay_error"}}).encode()
        handler.send_response(status)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _checked_body(self, handler) -> tuple[bytes | None, tuple | None]:
        """(body, None) for an acceptable request, else (None, (status, message))."""
        if not hmac.compare_digest(handler.headers.get("authorization", ""), f"Bearer {self.token}"):
            return None, (401, "bad token")
        if handler.path != PATH:
            return None, (404, f"only {PATH} is served")
        try:
            length = int(handler.headers.get("content-length", ""))
        except ValueError:
            return None, (411, "content-length required")
        if not 0 <= length <= self.max_body:
            return None, (413, "body too large")
        raw = handler.rfile.read(length)
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return None, (400, "body must be a JSON object")
        if body.get("model") != self.model:
            return None, (400, f"model must be {self.model}")
        return raw, None

    def _handle(self, handler) -> None:
        raw, rejected = self._checked_body(handler)
        if rejected:
            return self._reply(handler, *rejected)
        with self._lock:
            if len(self.calls) >= self.max_calls:
                return self._reply(handler, 429, "relay call limit reached for this session")
            record = {"started": time.time(), "retries": 0}
            self.calls.append(record)
        headers = {"content-type": "application/json",
                   "accept": "text/event-stream" if json.loads(raw).get("stream") else "application/json"}
        try:
            response = self._send(raw, headers, record)
        except httpx.HTTPError as e:
            record["error"] = type(e).__name__
            return self._reply(handler, 502, f"upstream unreachable: {type(e).__name__}")
        try:
            record.update(status=response.status_code, request_id=response.headers.get("x-amzn-requestid"))
            if response.is_redirect:
                record["error"] = "redirect refused"
                return self._reply(handler, 502, "upstream redirect refused")
            handler.send_response(response.status_code)
            handler.send_header("content-type", response.headers.get("content-type", "application/json"))
            handler.send_header("connection", "close")
            handler.end_headers()
            self._stream(response, handler, record)
        finally:
            response.close()
            record["total_s"] = round(time.time() - record["started"], 3)
            handler.close_connection = True

    def _send(self, raw: bytes, headers: dict, record: dict) -> httpx.Response:
        """Send upstream; return the first answer that is not worth retrying (headers read, body not)."""
        for attempt in range(len(self.retry_delays) + 1):
            try:
                response = self._client.send(self._client.build_request("POST", self.upstream, content=raw, headers=headers),
                                             stream=True)
            except httpx.TransportError:
                if attempt == len(self.retry_delays):
                    raise
            else:
                if response.status_code not in RETRY_STATUS or attempt == len(self.retry_delays):
                    return response
                response.close()
            record["retries"] += 1
            time.sleep(self.retry_delays[attempt])
        raise AssertionError("unreachable")

    def _stream(self, response: httpx.Response, handler, record: dict) -> None:
        """Pass the answer through unchanged; read the token usage from the final event on the way."""
        pending, error_text = b"", b""
        for chunk in response.iter_raw():
            if response.status_code != 200:
                error_text += chunk[: max(0, 1500 - len(error_text))]
            else:                      # an SSE event can span network chunks: look at whole lines only
                *lines, pending = (pending + chunk).split(b"\n")
                for line in lines:
                    self._read_usage(record, line)
            record.setdefault("first_byte_s", round(time.time() - record["started"], 3))
            handler.wfile.write(chunk)
            handler.wfile.flush()
        self._read_usage(record, pending)
        if error_text:
            record["error"] = error_text.decode(errors="replace")

    @staticmethod
    def _read_usage(record: dict, line: bytes) -> None:
        if line.startswith(b"data:") and any(event in line for event in USAGE_EVENTS):
            try:
                final = json.loads(line[5:]).get("response", {})
            except ValueError:
                return
            record.update(usage=final.get("usage") or {}, model_returned=final.get("model"))

    # --- what the runtime app reads ----------------------------------------------------

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._client.close()
