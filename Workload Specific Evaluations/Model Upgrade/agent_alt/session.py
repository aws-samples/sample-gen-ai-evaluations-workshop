"""One conversation with the alternative harness: its process, the conversation thread and the tool server.

A session owns three things for the length of one scenario: the harness process (started through its
Python SDK), a conversation thread that keeps the history between turns, and a tool-server child process
(travel_mcp_server.py) that serves the six travel tools. All model calls go to the signing relay
(signing_relay.py) on a loopback URL. The harness gets no AWS credentials: the environment it starts
with has every variable that looks like a key, token, secret, credential or AWS setting removed.

The tool server writes one receipt per call to a file, so the tool calls the module reports come from
the tool side, not from what the model says it did.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from openai_codex import ApprovalMode, Codex, CodexConfig, Sandbox

import travel_tools

HERE = Path(__file__).resolve().parent
TOKEN_ENV = "EVAL_TOKEN"            # the harness reads the relay's bearer token from this variable
PROVIDER = "relay"
SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "CREDENTIAL", "AWS_")
# Features that would add tools or instructions to the model's request; the agent under test has only
# the six travel tools and the system prompt.
FEATURES_OFF = ("shell_tool", "unified_exec", "apps", "multi_agent", "goals", "view_image", "image_generation",
                "plugins", "tool_suggest", "hooks", "memories", "sleep_tool")


def config_overrides(base_url: str, tool_server: dict) -> tuple[str, ...]:
    """The harness configuration, as `key=value` overrides (the same keys as its config file)."""
    p = f"model_providers.{PROVIDER}"
    env = "{" + ",".join(f"{k}={json.dumps(v)}" for k, v in tool_server["env"].items()) + "}"
    return (
        f'model_provider="{PROVIDER}"', f'{p}.name="{PROVIDER}"', f"{p}.base_url={json.dumps(base_url)}",
        f'{p}.env_key="{TOKEN_ENV}"', f'{p}.wire_api="responses"', f"{p}.requires_openai_auth=false",
        f"{p}.request_max_retries=0", f"{p}.stream_max_retries=0", f"{p}.supports_websockets=false",
        'web_search="disabled"', "include_permissions_instructions=false", "include_apps_instructions=false",
        "include_environment_context=false", 'model_reasoning_summary="none"', "skills.bundled.enabled=false",
        f"mcp_servers.travel.command={json.dumps(tool_server['command'])}",
        f"mcp_servers.travel.args={json.dumps(tool_server['args'])}", f"mcp_servers.travel.env={env}",
        "mcp_servers.travel.required=true", 'mcp_servers.travel.default_tools_approval_mode="approve"',
        *(f"features.{name}=false" for name in FEATURES_OFF),
    )


def clean_environment(extra: dict) -> dict:
    """This process's environment without secrets or AWS settings, plus `extra`."""
    env = {k: v for k, v in os.environ.items() if not any(word in k.upper() for word in SECRET_WORDS)}
    env.update(extra)
    return env


class Session:
    def __init__(self, *, codex_bin: str, relay_url: str, relay_token: str, model: str, instructions: str,
                 python: str, initial_state: dict | None = None, workdir: str | None = None):
        self.dir = Path(workdir or tempfile.mkdtemp(prefix="alt-session-"))
        (self.dir / "home").mkdir(parents=True, exist_ok=True)
        (self.dir / "workspace").mkdir(exist_ok=True)
        self.receipts, self.state, self.turn_file = (self.dir / n for n in ("receipts.jsonl", "state.json", "turn"))
        self.state.write_text(json.dumps({"initial_state": initial_state or {}}))
        self.turn_file.write_text("0")
        tool_server = {"command": python, "args": [str(HERE / "travel_mcp_server.py")], "env": {
            "TRAVEL_RECEIPTS": str(self.receipts), "TRAVEL_STATE": str(self.state), "TRAVEL_TURN_FILE": str(self.turn_file),
            "PYTHONPATH": os.pathsep.join(sorted({str(HERE), str(Path(travel_tools.__file__).resolve().parent)}))}}
        # ^ the tool server does not inherit the environment: it must find travel_tools.py (next to this file in the zip, in agent/ in the repo)
        self._codex = Codex(CodexConfig(
            codex_bin=codex_bin, cwd=str(self.dir / "workspace"),
            env=clean_environment({"CODEX_HOME": str(self.dir / "home"), TOKEN_ENV: relay_token}),
            config_overrides=config_overrides(relay_url, tool_server)))
        # The system prompt is the thread's base instructions. Read-only, no approvals: the only tools are the six.
        self._thread = self._codex.thread_start(
            model=model, model_provider=PROVIDER, base_instructions=instructions, sandbox=Sandbox.read_only,
            approval_mode=ApprovalMode.deny_all, ephemeral=True, cwd=str(self.dir / "workspace"))
        self.turn = 0

    def run(self, message: str) -> dict:
        """One user turn: the reply, this turn's tool calls (from the receipts) and the bookings afterwards."""
        self.turn += 1
        self.turn_file.write_text(str(self.turn))
        started = time.time()
        result = self._thread.run(message)
        ended = time.time()
        receipts = [json.loads(line) for line in self.receipts.read_text().splitlines()] if self.receipts.exists() else []
        calls = [{"name": r["name"], "input": r["input"], "result": r["result"], "started": r["started"], "ended": r["ended"]}
                 for r in receipts if r["turn"] == self.turn]
        saved = json.loads(self.state.read_text())     # the tool server adds "bookings" after its first call
        bookings = saved["bookings"] if "bookings" in saved else (saved["initial_state"].get("bookings") or {})
        return {"reply": result.final_response or "", "tool_calls": calls, "started": started, "ended": ended,
                "bookings": bookings}

    def close(self) -> None:
        try:
            self._codex.close()
        finally:
            shutil.rmtree(self.dir, ignore_errors=True)
