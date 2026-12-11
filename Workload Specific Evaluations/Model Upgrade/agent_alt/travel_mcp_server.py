"""The six travel tools as a stdio MCP server, for the alternative harness.

The tool functions and the mock booking state are agent/travel_tools.py, the same code the default agent
wraps as Strands tools, so both harnesses see the same tools, descriptions and data.

Every call is appended to the receipts file (one JSON line: turn, name, input, result, start and end
time), so the tool calls the module reports are what the tool side actually ran. After each call the
bookings are written to the state file, so the server can restart in the middle of a conversation without
losing them. It runs as a child process of the harness; the paths come from the environment:
    TRAVEL_RECEIPTS  receipts file         TRAVEL_STATE      state file (opening state, then bookings)
    TRAVEL_TURN_FILE file holding the current turn number
"""
from __future__ import annotations

import functools
import inspect
import json
import os
import time

import travel_tools as tools


def _read_json(path: str) -> dict:
    return json.loads(open(path).read()) if os.path.exists(path) else {}


def restore_state(state_path: str) -> None:
    """Load the scenario's opening bookings, or the bookings a previous run of this server left behind."""
    saved = _read_json(state_path)
    tools.load_state(saved.get("initial_state"))
    if "bookings" in saved:
        tools.bookings.clear()
        tools.bookings.update(saved["bookings"])
        tools.booking_counter = saved.get("counter", tools.booking_counter)


def recorded(fn, *, receipts: str, state_path: str, turn_file: str):
    """`fn` with the same signature and docstring, plus a receipt and a state save after each call."""
    @functools.wraps(fn)    # FastMCP reads the signature and docstring through __wrapped__
    def call(**kwargs):
        started = time.time()
        result = fn(**kwargs)
        try:
            turn = int(open(turn_file).read().strip())
        except (OSError, ValueError):
            turn = -1
        with open(receipts, "a") as f:
            f.write(json.dumps({"turn": turn, "name": fn.__name__, "input": kwargs, "result": result,
                                "started": started, "ended": time.time()}) + "\n")
        saved = _read_json(state_path)
        saved.update(bookings=tools.bookings, counter=tools.booking_counter)
        with open(state_path, "w") as f:
            json.dump(saved, f)
        return result
    call.__signature__ = inspect.signature(fn)
    return call


def build_server(receipts: str, state_path: str, turn_file: str):
    from mcp.server.fastmcp import FastMCP

    restore_state(state_path)
    server = FastMCP("travel")
    for fn in tools.ALL_TOOL_FUNCTIONS:
        server.tool(name=fn.__name__)(recorded(fn, receipts=receipts, state_path=state_path, turn_file=turn_file))
    return server


if __name__ == "__main__":
    build_server(os.environ["TRAVEL_RECEIPTS"], os.environ["TRAVEL_STATE"], os.environ["TRAVEL_TURN_FILE"]).run()
