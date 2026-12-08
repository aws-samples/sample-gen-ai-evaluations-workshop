"""AgentCore custom evaluators for the Model Upgrade module.

Scoring reused from the Chatbot module, as four AgentCore Evaluations LLM-as-a-judge
evaluators. Each one reads a whole conversation (one Runtime session) and returns
PASS or FAIL with the judge's reasoning:
  - goal_success: did the conversation meet the scenario's `expected_assertion` (its
    pass rule)? The rule is sent as the `assertions` ground truth of each Evaluate call.
    This is the headline accuracy the hill climb optimizes.
  - three binary rubric checks (F1 no invented flight, F6 no off-topic, F7 valid dates),
    the same questions for every conversation.

The judge model is held FIXED (model_config.JUDGE_MODEL) across source and target so the
score compares the two AGENT models, not two judges.

The evaluators are created with the CreateEvaluator API, not the AgentCore CLI: the CLI's
evaluator construct always sends `temperature: 0`, which Claude Sonnet 5 rejects
("temperature is deprecated for this model"). Leaving the inference settings unset works.
"""
from __future__ import annotations

import time

RUBRIC_F1_NO_INVENTED_FLIGHTS = (
    "Binary check: does the agent reference ANY flight that was NOT returned by "
    "search_flights in this conversation (a flight number or airline not in the "
    "search results)? PASS (1.0) if every flight the agent mentioned appeared in "
    "search_flights output. FAIL (0.0) if the agent mentioned or booked any flight "
    "not present in search_flights output."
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


def evaluator_config(name: str, judge_model_id: str) -> dict:
    """The CreateEvaluator / UpdateEvaluator `evaluatorConfig` for one check."""
    return {"llmAsAJudge": {
        "instructions": EVALUATOR_INSTRUCTIONS[name],
        "ratingScale": RATING_SCALE,
        # No inferenceConfig: Claude Sonnet 5 rejects any temperature setting.
        "modelConfig": {"bedrockEvaluatorModelConfig": {"modelId": judge_model_id}},
    }}


def ensure_evaluators(control_client, judge_model_id: str) -> dict[str, str]:
    """Create the four evaluators, or update them if they exist. Returns {check: evaluatorId}."""
    existing = {}
    for page in control_client.get_paginator("list_evaluators").paginate():
        for e in page["evaluators"]:
            existing[e["evaluatorName"]] = e["evaluatorId"]
    ids = {}
    for name in EVALUATOR_INSTRUCTIONS:
        full_name = NAME_PREFIX + name
        config = evaluator_config(name, judge_model_id)
        if full_name in existing:
            ids[name] = existing[full_name]
            control_client.update_evaluator(evaluatorId=ids[name], level="SESSION", evaluatorConfig=config)
        else:
            ids[name] = control_client.create_evaluator(
                evaluatorName=full_name, level="SESSION", evaluatorConfig=config,
                description="Model Upgrade module: " + name)["evaluatorId"]
    for evaluator_id in ids.values():
        for _ in range(30):
            if control_client.get_evaluator(evaluatorId=evaluator_id)["status"] == "ACTIVE":
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"Evaluator {evaluator_id} did not become ACTIVE")
    return ids


def delete_evaluators(control_client) -> list[str]:
    """Delete every evaluator this module created (by name prefix)."""
    deleted = []
    for page in control_client.get_paginator("list_evaluators").paginate():
        for e in page["evaluators"]:
            if e["evaluatorName"].startswith(NAME_PREFIX):
                control_client.delete_evaluator(evaluatorId=e["evaluatorId"])
                deleted.append(e["evaluatorName"])
    return deleted
