"""The shared tool code and agent_alt/travel_mcp_server.py: same tools, same results, same state as the Strands agent."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MODULE / "agent"), str(MODULE / "agent_alt")]

pytest.importorskip("mcp")
import travel_agent as strands_side  # noqa: E402
import travel_mcp_server as mcp_side  # noqa: E402
import travel_tools  # noqa: E402

OPENING = {"bookings": {"FLT-0001": {"type": "flight", "flight": "AA101", "passenger": "A B", "route": "JFK -> LHR",
                                     "date": "2026-12-20", "status": "Confirmed"}}}
CALLS = [
    ("search_flights", {"origin": "JFK", "destination": "LHR", "departure_date": "2026-12-20"}),
    ("search_hotels", {"city": "London", "check_in": "2026-12-20", "check_out": "2026-12-23", "guests": 2}),
    ("book_hotel", {"hotel_name": "City Center Inn", "guest_name": "A B", "city": "London", "check_in": "2026-12-20", "check_out": "2026-12-23"}),
    ("book_flight", {"flight_number": "BA202", "passenger_name": "A B", "origin": "JFK", "destination": "LHR", "travel_date": "2026-12-20"}),
    ("cancel_booking", {"booking_ref": "FLT-0001"}),
    ("cancel_booking", {"booking_ref": "NOPE-1"}),
    ("get_bookings", {}),
]


def paths(tmp_path):
    return {"receipts": str(tmp_path / "receipts.jsonl"), "state_path": str(tmp_path / "state.json"), "turn_file": str(tmp_path / "turn")}


def served(server):
    return {t.name: t for t in asyncio.run(server.list_tools())}


def test_the_strands_agent_still_gets_the_same_six_tools():
    assert [t.__name__ for t in strands_side.ALL_TOOLS] == [f.__name__ for f in travel_tools.ALL_TOOL_FUNCTIONS]
    assert strands_side.bookings is travel_tools.bookings          # runtime_app returns ta.bookings: it must be the live dict
    assert strands_side.compose_system_prompt("x") == travel_tools.compose_system_prompt("x")
    assert travel_tools.POLICY_RULES in strands_side.compose_system_prompt("x")


def test_tool_list_matches_what_strands_shows_the_model(tmp_path):
    tools = served(mcp_side.build_server(**paths(tmp_path)))
    for strands_tool in strands_side.ALL_TOOLS:
        spec = strands_tool.tool_spec
        mine = tools[spec["name"]]
        # MCP shows the whole docstring (summary plus Args); Strands shows the summary and puts the Args in the schema
        assert mine.description.strip().startswith(spec["description"].strip())
        schema, expected = mine.inputSchema, spec["inputSchema"]["json"]
        assert set(schema["properties"]) == set(expected["properties"])
        assert set(schema.get("required", [])) == set(expected.get("required", []))


def test_same_calls_give_the_same_results_and_bookings(tmp_path):
    strands_side.load_state(OPENING)
    expected = [str(getattr(strands_side, name)(**args)) for name, args in CALLS]
    expected_bookings = json.loads(json.dumps(strands_side.bookings))

    state = tmp_path / "state.json"
    state.write_text(json.dumps({"initial_state": OPENING}))
    server = mcp_side.build_server(**paths(tmp_path))
    got = []
    for name, args in CALLS:
        content, _structured = asyncio.run(server.call_tool(name, args))
        got.append(content[0].text)
    assert got == expected
    assert json.loads(state.read_text())["bookings"] == expected_bookings


def test_each_call_leaves_a_receipt_with_the_turn_number(tmp_path):
    p = paths(tmp_path)
    Path(p["turn_file"]).write_text("3")
    server = mcp_side.build_server(**p)
    asyncio.run(server.call_tool("get_bookings", {}))
    (receipt,) = [json.loads(line) for line in Path(p["receipts"]).read_text().splitlines()]
    assert (receipt["turn"], receipt["name"], receipt["input"]) == (3, "get_bookings", {})
    assert receipt["ended"] >= receipt["started"]


def test_a_restarted_server_keeps_the_bookings(tmp_path):
    p = paths(tmp_path)
    Path(p["state_path"]).write_text(json.dumps({"initial_state": OPENING}))
    first = mcp_side.build_server(**p)
    asyncio.run(first.call_tool("book_hotel", dict(CALLS[2][1])))          # HTL-0002
    second = mcp_side.build_server(**p)                                    # new process: loads state from the file
    asyncio.run(second.call_tool("book_flight", dict(CALLS[3][1])))
    refs = json.loads(Path(p["state_path"]).read_text())["bookings"]
    assert list(refs) == ["FLT-0001", "HTL-0002", "FLT-0003"]


def test_the_agent_module_imports_both_ways():
    """The notebook and live_run.py import `agent.travel_agent`; the Runtime and the other tests import `travel_agent`."""
    import importlib
    packaged = importlib.import_module("agent.travel_agent")
    assert [t.__name__ for t in packaged.ALL_TOOLS] == [t.__name__ for t in strands_side.ALL_TOOLS]
    assert packaged.POLICY_RULES == strands_side.POLICY_RULES
