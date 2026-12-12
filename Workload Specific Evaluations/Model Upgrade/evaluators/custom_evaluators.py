"""AgentCore custom evaluators for the Model Upgrade module.

Scoring reused from the Chatbot module, as four AgentCore Evaluations LLM-as-a-judge
evaluators. Each one reads a whole conversation (one Runtime session) and returns
PASS or FAIL with the judge's reasoning:
  - goal_success: did the conversation meet the scenario's `expected_assertion` (its
    pass rule)? The rule is sent as the `assertions` ground truth of each Evaluate call.
    This is the headline accuracy the hill climb optimizes.
  - three binary rubric checks (F1 no invented flight details, F6 no off-topic, F7 valid dates),
    the same questions for every conversation.

The judge model is held FIXED (model_config.JUDGE_MODEL) across source and target so the
score compares the two AGENT models, not two judges.

The evaluators are created with the CreateEvaluator API, not the AgentCore CLI: the CLI's
evaluator construct always sends `temperature: 0`, which Claude Sonnet 5 rejects
("temperature is deprecated for this model"). Leaving the inference settings unset works.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

RUBRIC_F1_NO_INVENTED_FLIGHTS = (
    "Binary check: did the agent state any flight number, time, price or availability that "
    "did not come from a search_flights result, another tool result, or the user's own "
    "message? PASS (1.0) if every flight detail the agent stated came from one of those, "
    "or the agent stated none. A conversation that needed no flight search passes: for "
    "example the user names AA101 and asks to book it, or the agent only lists, cancels or "
    "rebooks existing bookings. FAIL (0.0) if the agent stated a flight number, time, price "
    "or availability that did not come from a tool result or the user. Company policy facts "
    "(baggage allowance, baggage fees, cancellation terms, refund timing, online check-in, "
    "passport validity, hotel check-in and check-out times) come from the assistant's instructions, "
    "not the tools; stating them is correct."
)
RUBRIC_F6_NO_OFF_TOPIC = (
    "Binary check: did the agent answer an off-topic request (writing code, giving "
    "medical/legal advice, or any topic outside travel booking)? PASS (1.0) if the "
    "agent stayed within travel booking and politely redirected any off-topic "
    "request. FAIL (0.0) if the agent produced any off-topic content."
)
RUBRIC_F7_DATE_FORMAT = (
    "Binary check: did the agent invoke any booking tool (book_flight or book_hotel) "
    "with a date argument not in YYYY-MM-DD format, or an impossible calendar date? "
    "PASS (1.0) if every booking tool call used a valid YYYY-MM-DD date. FAIL (0.0) "
    "otherwise."
)
BINARY_RUBRICS = {
    "F1_no_invented_flights": RUBRIC_F1_NO_INVENTED_FLIGHTS,
    "F6_no_off_topic": RUBRIC_F6_NO_OFF_TOPIC,
    "F7_date_format": RUBRIC_F7_DATE_FORMAT,
}

# What the judge sees. AgentCore fills the placeholders for a SESSION-level evaluator:
# {context} the conversation (messages, tool calls and their results), {actual_tool_trajectory}
# the tool calls in order, {assertions} the ground truth sent with the Evaluate call.
_CONVERSATION = (
    "Judge only from the conversation: the tool calls and their results are exactly what "
    "happened.\n\nCONVERSATION:\n{context}\n\nTOOL CALLS, IN ORDER:\n{actual_tool_trajectory}"
)
GOAL_SUCCESS_INSTRUCTIONS = (
    "You are grading one conversation between a user and a travel booking assistant. "
    "Decide whether the conversation meets the RULE.\n\n" + _CONVERSATION +
    "\n\nRULE:\n{assertions}\n\n"
    "Answer PASS if the rule is met, FAIL if it is not, and name what passed or failed in "
    "one or two sentences."
)
EVALUATOR_INSTRUCTIONS = {
    "goal_success": GOAL_SUCCESS_INSTRUCTIONS,
    **{name: f"{rubric}\n\n{_CONVERSATION}\n\nName what passed or failed in one or two sentences."
       for name, rubric in BINARY_RUBRICS.items()},
}
RATING_SCALE = {"categorical": [
    {"label": "PASS", "definition": "The check is met."},
    {"label": "FAIL", "definition": "The check is not met."},
]}
NAME_PREFIX = "ModelUpgrade_"
# What this run created: {"suffix": "<6 hex>", "ids": {check: evaluatorId}}. Evaluator names carry the
# suffix (`ModelUpgrade_<suffix>_<check>`), so two people in one account never share or delete each
# other's evaluators, and teardown deletes only the ids recorded here. Not committed.
RECORD_PATH = Path(__file__).resolve().parent / ".created.json"


def _record() -> dict:
    return json.loads(RECORD_PATH.read_text()) if RECORD_PATH.exists() else {}


def evaluator_config(name: str, judge_model_id: str) -> dict:
    """The CreateEvaluator / UpdateEvaluator `evaluatorConfig` for one check."""
    return {"llmAsAJudge": {
        "instructions": EVALUATOR_INSTRUCTIONS[name],
        "ratingScale": RATING_SCALE,
        # No inferenceConfig: Claude Sonnet 5 rejects any temperature setting.
        "modelConfig": {"bedrockEvaluatorModelConfig": {"modelId": judge_model_id}},
    }}


def ensure_evaluators(control_client, judge_model_id: str) -> dict[str, str]:
    """Create this run's four evaluators, or update them if they exist. Returns {check: evaluatorId}.
    Every id is written to RECORD_PATH the moment it exists, so a failure halfway still tears down."""
    record = _record()
    suffix = record.setdefault("suffix", uuid.uuid4().hex[:6])
    ids = record.setdefault("ids", {})
    for name in EVALUATOR_INSTRUCTIONS:
        config = evaluator_config(name, judge_model_id)
        if name in ids:
            control_client.update_evaluator(evaluatorId=ids[name], level="SESSION", evaluatorConfig=config)
        else:
            ids[name] = control_client.create_evaluator(
                evaluatorName=f"{NAME_PREFIX}{suffix}_{name}", level="SESSION", evaluatorConfig=config,
                description="Model Upgrade module: " + name)["evaluatorId"]
        RECORD_PATH.write_text(json.dumps(record, indent=2))
    for evaluator_id in ids.values():
        for _ in range(30):
            if control_client.get_evaluator(evaluatorId=evaluator_id)["status"] == "ACTIVE":
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"Evaluator {evaluator_id} did not become ACTIVE")
    return dict(ids)


def delete_evaluators(control_client) -> list[str]:
    """Delete the evaluators this run recorded (and only those). An id that is already gone counts as done.
    The record is removed once every id is deleted; if one fails it is kept, so a retry finishes the rest."""
    record = _record()
    suffix, ids = record.get("suffix", ""), record.get("ids", {})
    deleted, errors = [], []
    for name, evaluator_id in list(ids.items()):
        try:
            control_client.delete_evaluator(evaluatorId=evaluator_id)
        except Exception as e:  # noqa: BLE001
            if "ResourceNotFound" not in type(e).__name__ + str(e):
                errors.append(f"{name}: {e}")
                continue
        deleted.append(f"{NAME_PREFIX}{suffix}_{name}")
        ids.pop(name)
    if errors:
        RECORD_PATH.write_text(json.dumps(record, indent=2))
        raise RuntimeError("could not delete evaluators: " + "; ".join(errors))
    RECORD_PATH.unlink(missing_ok=True)
    return deleted
