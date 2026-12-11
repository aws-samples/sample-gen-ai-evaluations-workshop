"""A small local stand-in for the Gateway's /responses route (server-sent events), for the offline tests.

    with StubResponses(tool_call=("mcp__travel", "get_bookings", "{}")) as stub:
        ... send requests to stub.base_url + "/responses"; stub.requests holds each request's headers and body

Answers a request that has no tool result yet with the configured tool call (or with text when none is
configured), and answers once a tool result is in the input with text. Each answer reports 10 input and
5 output tokens. `script` is a list of HTTP statuses to return first (for example [503, 503]); a status of
302 answers with a redirect.
"""
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _event(name, data):
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


class StubResponses:
    def __init__(self, tool_call=None, script=()):
        self.tool_call, self.script, self.requests = tool_call, list(script), []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                stub._answer(self)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/inference/v1"

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()

    def _answer(self, handler):
        raw = handler.rfile.read(int(handler.headers.get("content-length", 0)))
        body = json.loads(raw)
        self.requests.append({"headers": {k.lower(): v for k, v in handler.headers.items()}, "body": body, "path": handler.path})
        status = self.script.pop(0) if self.script else 200
        if status == 302:
            handler.send_response(302)
            handler.send_header("location", "http://127.0.0.1:1/elsewhere")
            handler.send_header("content-length", "0")
            handler.end_headers()
            return
        if status != 200:
            data = json.dumps({"error": {"message": f"stub status {status}"}}).encode()
            handler.send_response(status)
            handler.send_header("content-type", "application/json")
            handler.send_header("content-length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
            return
        has_result = any(isinstance(i, dict) and i.get("type") == "function_call_output" for i in body.get("input", []))
        events = [_event("response.created", {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}})]
        if self.tool_call and not has_result:
            namespace, name, arguments = self.tool_call
            item = {"type": "function_call", "id": "fc_1", "call_id": "call_" + uuid.uuid4().hex[:8], "name": name,
                    "arguments": arguments, "status": "completed", "namespace": namespace}
        else:
            item = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "stub reply", "annotations": []}]}
            events.append(_event("response.output_text.delta", {"type": "response.output_text.delta", "item_id": "msg_1",
                                                                "output_index": 0, "content_index": 0, "delta": "stub reply"}))
        events.append(_event("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": item}))
        events.append(_event("response.completed", {"type": "response.completed", "response": {
            "id": "resp_1", "object": "response", "status": "completed", "model": body.get("model", "stub"), "output": [item],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}}))
        data = b"".join(events)
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("content-length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
