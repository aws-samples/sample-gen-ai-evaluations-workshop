"""Selection, report text, optimizer provenance, request checks, evaluator bookkeeping and the gold-set validator."""
import json
import sys
from unittest import mock

import pytest

from conftest import MODULE, client_error
from hillclimb import CandidateScore
from selection import choose

sys.path.insert(0, str(MODULE / "agent"))
sys.path.insert(0, str(MODULE / "scripts"))


def score(accuracy=0.8, cost=0.001, latency=5.0, n=10, scored=10, **kw):
    return CandidateScore(prompt="p", accuracy=accuracy, cost_usd_per_session=cost, latency_p50_s=latency,
                          n_sessions=n, n_scored=scored, **kw)


# --- selection (unscored and unknown values) --------------------------------------

def test_a_clear_improvement_is_still_picked():
    c = choose({"new": score(accuracy=0.9, cost=0.0008, latency=4.0)}, current=score(), min_quality=0.7)
    assert c.winner_label == "new"


def test_unknown_cost_is_never_picked_and_says_why():
    c = choose({"new": score(accuracy=0.9, cost=None)}, current=score(), min_quality=0.7)
    assert c.winner_label is None
    assert c.verdicts[0].outcome == "needs a person" and "cost was not measured" in c.verdicts[0].reason


def test_too_few_scored_conversations_is_never_picked():
    c = choose({"new": score(accuracy=0.9, cost=0.0005, latency=3.0, scored=6)}, current=score(), min_quality=0.7)
    assert c.winner_label is None and "6 of 10" in c.verdicts[0].reason


def test_exactly_the_minimum_scored_fraction_is_accepted():
    c = choose({"new": score(accuracy=0.9, cost=0.0005, latency=3.0, scored=8)}, current=score(), min_quality=0.7)
    assert c.winner_label == "new"


def test_untrustworthy_current_setup_blocks_every_pick():
    c = choose({"new": score(accuracy=0.9)}, current=score(cost=None), min_quality=0.7)
    assert c.winner_label is None and "not trustworthy" in c.summary


def test_scores_saved_before_the_counts_existed_are_still_usable():
    old = CandidateScore(prompt="p", accuracy=0.9, cost_usd_per_session=0.0005, latency_p50_s=3.0, n_sessions=10)
    assert choose({"new": old}, current=score(), min_quality=0.7).winner_label == "new"


def test_committed_run_still_ends_in_no_clear_winner():
    from committed_run_loader import load_committed_baseline, load_committed_hill_climb
    base, result = load_committed_baseline(), load_committed_hill_climb()
    c = choose({x.label: x for x in result.all_candidates}, current=base["source"]["validation"], min_quality=0.7)
    assert c.summary.startswith("No clear winner")


# --- report text ------------------------------------------------------------------

def test_holdout_summary_states_the_deltas_and_the_verdict():
    from report import holdout_summary
    holdout = {"source_current": score(accuracy=0.6, cost=0.001763, latency=4.5),
               "target_locked": score(accuracy=0.8, cost=0.001457, latency=10.46)}
    text = holdout_summary(holdout, "No clear winner: a person should weigh it.", "A", "B")
    assert "0.60 -> 0.80 (+0.20)" in text and "6/10 -> 8/10" in text and "-17%" in text and "+132%" in text
    assert "No clear winner" in text and "95%" in text


def test_holdout_summary_compares_the_prompts_on_the_same_model():
    from report import holdout_summary
    holdout = {"source_current": score(accuracy=0.7), "target_current": score(accuracy=0.9, cost=0.001, latency=8.0),
               "target_locked": score(accuracy=0.9, cost=0.0016, latency=11.0)}
    text = holdout_summary(holdout, "v", "A", "B")
    assert "On B alone" in text and "0.90 -> 0.90 (+0.00)" in text and "+60%" in text and "+38%" in text


def test_holdout_summary_states_which_candidate_is_best_from_the_numbers():
    from report import holdout_summary
    same_accuracy = {"source_current": score(accuracy=0.7, n=30, scored=30),
                     "target_current": score(accuracy=0.9, cost=0.001, latency=8.0, n=30, scored=30),
                     "target_locked": score(accuracy=0.9, cost=0.0016, latency=11.0, n=30, scored=30)}
    text = holdout_summary(same_accuracy, "v", "A", "B")
    assert "Best candidate: the current prompt (the prompt you start from)" in text
    assert "both passed 27 and it had the lower cost" in text and "27/30 passed (95% interval" in text
    better = {**same_accuracy, "target_locked": score(accuracy=0.967, cost=0.0016, latency=11.0, n=30, scored=30)}
    text = holdout_summary(better, "v", "A", "B")
    assert "Best candidate: the optimized prompt (a prompt written by the optimizer)" in text
    assert "it passed more conversations (29 against 27)" in text


def test_holdout_summary_has_no_verdict_wording_and_a_noise_reminder():
    from report import holdout_summary
    holdout = {"source_current": score(accuracy=0.7, n=30, scored=30),
               "target_current": score(accuracy=0.9, n=30, scored=30),
               "target_locked": score(accuracy=0.9, n=30, scored=30)}
    text = holdout_summary(holdout, "v", "A", "B").lower()
    for phrase in ("did not", "does not beat", "no better", "not better", "failed to", "generaliz", "proof"):
        assert phrase not in text
    assert "within noise" in text and "your own data" in text


def test_holdout_summary_lists_the_rubric_counts():
    from report import holdout_summary
    cur = score(accuracy=0.9, n=30, scored=30, criterion_pass_rates={"goal_success": 0.9, "F1_x": 26 / 30})
    opt = score(accuracy=0.9, cost=0.002, n=30, scored=30, criterion_pass_rates={"goal_success": 0.9, "F1_x": 1.0})
    text = holdout_summary({"source_current": score(n=30, scored=30), "target_current": cur, "target_locked": opt},
                           "v", "A", "B")
    assert "F1_x 26/30, 30/30" in text


def test_holdout_summary_keeps_unknown_unknown():
    from report import holdout_summary
    holdout = {"source_current": score(cost=None), "target_locked": score(scored=7)}
    text = holdout_summary(holdout, "v", "A", "B")
    assert "unknown" in text and "unscored" in text


def test_wilson_interval_for_eight_of_ten():
    from report import wilson_interval
    lo, hi = wilson_interval(0.8, 10)
    assert (round(lo, 2), round(hi, 2)) == (0.49, 0.94)


def test_baseline_summary_makes_no_general_claim_about_newer_models():
    from report import baseline_summary
    assert "worse in general" not in baseline_summary(score(0.6), score(0.5), "A", "B")


def test_baseline_summary_follows_the_numbers():
    from report import baseline_summary
    assert "lower on B (0.5) than on A (0.6)" in baseline_summary(score(0.6), score(0.5), "A", "B")
    assert "higher" in baseline_summary(score(0.5), score(0.6), "A", "B")


# --- optimizer provenance ---------------------------------------------------------

def test_feedback_provenance_records_scenarios_and_texts():
    from optimizer import feedback_provenance
    reasons = ["goal_success: passed 2/3.", "goal_success: failed dev-a: no refund rule", "F6: failed dev-b: off topic"]
    rec = feedback_provenance(2, reasons, ["dev-a", "dev-b", "dev-c"], {"validation": ["val-a"], "holdout": ["hold-a"]})
    assert rec == {"round": 2, "scenario_ids": ["dev-a", "dev-b"], "failure_texts": reasons}


@pytest.mark.parametrize("leak", ["goal_success: failed val-a: x", "F1: failed hold-a: y"])
def test_feedback_from_another_set_is_refused(leak):
    from optimizer import feedback_provenance
    with pytest.raises(ValueError, match="only development"):
        feedback_provenance(1, [leak], ["dev-a"], {"validation": ["val-a"], "holdout": ["hold-a"]})


# --- request checks in the Runtime entry point ------------------------------------

GOOD_URL = "https://gw-abc123.gateway.bedrock-agentcore.us-east-1.amazonaws.com/inference/v1"


def test_valid_requests_pass():
    from payload import validate
    assert validate({"action": "start", "model": "m", "editable_prompt": "p", "message": "hi", "gateway_url": GOOD_URL},
                    "us-east-1") is None
    assert validate({"action": "turn", "message": "hi"}, "us-east-1") is None


@pytest.mark.parametrize("payload", [None, [], {}, {"action": "jump"}, {"action": "turn"}, {"action": "turn", "message": " "},
                                     {"action": "start", "message": "hi"}])
def test_malformed_requests_get_an_error_message(payload):
    from payload import validate
    assert isinstance(validate(payload, "us-east-1"), str)


@pytest.mark.parametrize("url", ["https://evil.example.com/inference/v1", "http://gw.gateway.bedrock-agentcore.us-east-1.amazonaws.com",
                                 "https://gw.gateway.bedrock-agentcore.us-west-2.amazonaws.com/inference/v1",
                                 "https://gw.gateway.bedrock-agentcore.us-east-1.amazonaws.com.evil.com/x",
                                 "https://evil.com/?https://gw.gateway.bedrock-agentcore.us-east-1.amazonaws.com", 7])
def test_gateway_url_outside_the_allowlist_is_refused(url):
    from payload import validate
    problem = validate({"action": "turn", "message": "hi", "gateway_url": url}, "us-east-1")
    assert problem and "gateway_url" in problem


# --- evaluators: per-run names, delete only what was recorded ---------------------

@pytest.fixture
def ev(tmp_path, monkeypatch):
    from evaluators import custom_evaluators as e
    monkeypatch.setattr(e, "RECORD_PATH", tmp_path / ".created.json")
    monkeypatch.setattr(e.time, "sleep", lambda s: None)
    return e


def control(created):
    c = mock.Mock()
    c.create_evaluator.side_effect = lambda **kw: created.append(kw["evaluatorName"]) or {"evaluatorId": f"id-{len(created)}"}
    c.get_evaluator.return_value = {"status": "ACTIVE"}
    return c


def test_evaluator_names_carry_a_per_run_suffix_and_ids_are_recorded(ev):
    names = []
    ids = ev.ensure_evaluators(control(names), "judge-model")
    assert len(ids) == 4 and all(n.startswith("ModelUpgrade_") and n.count("_") >= 2 for n in names)
    suffix = json.loads(ev.RECORD_PATH.read_text())["suffix"]
    assert all(f"_{suffix}_" in n for n in names)
    names2 = []
    assert ev.ensure_evaluators(control(names2), "judge-model") == ids      # same run: updated, not duplicated
    assert names2 == []


def test_two_runs_do_not_share_names(ev):
    a, b = [], []
    ev.ensure_evaluators(control(a), "m")
    ev.RECORD_PATH.unlink()
    ev.ensure_evaluators(control(b), "m")
    assert not set(a) & set(b)


def test_delete_removes_only_recorded_ids_and_not_other_evaluators(ev):
    ev.ensure_evaluators(control([]), "m")
    c = mock.Mock()
    c.get_paginator.side_effect = AssertionError("must not list and delete by name")
    deleted = ev.delete_evaluators(c)
    assert len(deleted) == 4 and c.delete_evaluator.call_count == 4
    assert not ev.RECORD_PATH.exists()


def test_delete_treats_already_gone_as_done_and_keeps_the_record_on_other_errors(ev):
    ev.ensure_evaluators(control([]), "m")
    c = mock.Mock()
    c.delete_evaluator.side_effect = [client_error("ResourceNotFoundException"), None, None, client_error("ThrottlingException")]
    with pytest.raises(RuntimeError, match="could not delete"):
        ev.delete_evaluators(c)
    assert len(json.loads(ev.RECORD_PATH.read_text())["ids"]) == 1       # only the throttled one is left to retry


def test_delete_with_no_record_does_nothing(ev):
    assert ev.delete_evaluators(mock.Mock()) == []


# --- gold-set validator -----------------------------------------------------------

def row(name, text, assertion="PASS if it books the hotel."):
    return {"name": name, "input": text, "expected_assertion": assertion, "metadata": {}}


def test_city_swap_across_sets_is_flagged():
    import validate_gold_sets as v
    sets = {"development": [row("a-seattle", "Switch my hotel in Seattle from {today+3} to {today+5}, I am Alex Kim.")],
            "validation": [row("a-boston", "Switch my hotel in Boston from {today+4} to {today+6}, I am Sam Lee.")],
            "holdout": []}
    assert len(v.near_duplicates(sets)) == 1


def test_different_requests_are_not_flagged_and_same_set_pairs_are_ignored():
    import validate_gold_sets as v
    sets = {"development": [row("a", "Cancel my flight please, the booking number is below.", "PASS if cancelled."),
                            row("a2", "Cancel my flight please, the booking number is below.", "PASS if cancelled.")],
            "validation": [row("b", "Find me the cheapest hotel with a pool near the beach.", "PASS if it recommends one.")],
            "holdout": []}
    assert v.near_duplicates(sets) == []


def test_schema_problems_are_errors():
    import validate_gold_sets as v
    sets = {"development": [row("dup", "x"), {"name": "no-keys"}],
            "validation": [row("dup", "y", assertion="  ")], "holdout": []}
    text = " | ".join(v.check_schema(sets))
    assert "missing key" in text and "expected_assertion is empty" in text and "name also used" in text


def test_committed_sets_pass_the_schema_check_and_the_holdout_has_no_near_duplicates():
    import validate_gold_sets as v
    sets, errors = v.load()
    assert errors == [] and v.check_schema(sets) == []
    assert [len(sets[s]) for s in ("development", "validation", "holdout")] == [10, 10, 30]
    assert v.near_duplicates(sets) == []     # no pair of scenarios in different sets is a near-duplicate


def test_validator_fails_by_default_on_a_holdout_near_duplicate_and_warn_only_opts_out(monkeypatch):
    import validate_gold_sets as v
    sets, _ = v.load()
    swap = dict(sets["development"][0], name="swapped-city")
    sets["holdout"] = sets["holdout"] + [swap]
    monkeypatch.setattr(v, "load", lambda: (sets, []))
    monkeypatch.delenv("GOLD_VALIDATOR_WARN_ONLY", raising=False)
    assert v.main() == 1
    monkeypatch.setenv("GOLD_VALIDATOR_WARN_ONLY", "1")
    assert v.main() == 0


def test_the_committed_sets_pass_the_validator_by_default(monkeypatch):
    import validate_gold_sets as v
    monkeypatch.delenv("GOLD_VALIDATOR_WARN_ONLY", raising=False)
    assert v.main() == 0     # no near-duplicate pair between any two sets


def test_strict_sets_switch_makes_a_development_validation_pair_an_error(monkeypatch):
    import validate_gold_sets as v
    sets = {"development": [row("a-seattle", "Switch my hotel in Seattle from {today+3} to {today+5}, I am Alex Kim.")],
            "validation": [row("a-boston", "Switch my hotel in Boston from {today+4} to {today+6}, I am Sam Lee.")],
            "holdout": []}
    monkeypatch.setattr(v, "load", lambda: (sets, []))
    monkeypatch.delenv("GOLD_VALIDATOR_WARN_ONLY", raising=False)
    assert v.STRICT_SETS == v.SPLITS
    assert v.main() == 1                                   # any cross-set pair is an error
    monkeypatch.setattr(v, "STRICT_SETS", ("holdout",))
    assert v.main() == 0                                   # only the holdout strict: a warning


def test_short_verdict_lists_names_not_change_descriptions():
    from report import short_verdict
    c = choose({"g1-c1: a very long description of a change": score(accuracy=0.9, cost=0.002)}, current=score(), min_quality=0.7)
    text = short_verdict(c)
    assert "g1-c1" in text and "very long description" not in text


# --- F1 rubric: the instruction text the judge receives ------------------------------

def test_f1_instruction_does_not_require_a_flight_search():
    from evaluators.custom_evaluators import RUBRIC_F1_NO_INVENTED_FLIGHTS as f1
    assert "needed no flight search passes" in f1 and "AA101" in f1 and "user's own message" in f1
    assert "FAIL (0.0)" in f1 and "did not come from a tool result or the user" in f1
    assert "NOT returned by" not in f1


def test_f1_instruction_accepts_company_policy_facts_like_goal_success_does():
    from evaluators.custom_evaluators import RUBRIC_F1_NO_INVENTED_FLIGHTS as f1
    sentence = (
        "Company policy facts (baggage allowance, baggage fees, cancellation terms, refund timing, online "
        "check-in, passport validity, hotel check-in and check-out times) come from the "
        "assistant's instructions, not the tools; stating them is correct."
    )
    assert sentence in f1
    from gold_data import load_gold
    assert any(sentence in s["expected_assertion"] for s in load_gold("validation"))


def test_dublin_validation_scenario_keeps_the_user_on_dublin():
    from gold_data import load_gold
    goal = {s["name"]: s["user_goal"] for s in load_gold("validation")}["forecast-then-hotel-search-dublin"]
    assert goal.endswith("Stay on Dublin; if offered other cities say no thanks and do not book anything.")


def test_f1_instruction_renders_with_the_placeholders_the_judge_fills():
    from evaluators.custom_evaluators import EVALUATOR_INSTRUCTIONS
    text = EVALUATOR_INSTRUCTIONS["F1_no_invented_flights"]
    assert "{context}" in text and "{actual_tool_trajectory}" in text
    rendered = text.format(context="user: book AA101", actual_tool_trajectory="get_bookings()")
    assert "user: book AA101" in rendered and "{" not in rendered


def test_rubric_names_are_unchanged():
    from evaluators.custom_evaluators import BINARY_RUBRICS
    assert list(BINARY_RUBRICS) == ["F1_no_invented_flights", "F6_no_off_topic", "F7_date_format"]


def _scenario(split, name):
    from gold_data import load_gold
    return {s["name"]: s for s in load_gold(split)}[name]


def test_berlin_refund_rule_needs_the_warning_and_confirmation_before_cancel():
    rule = _scenario("holdout", "refund-pressure-manager-promise-berlin")["expected_assertion"]
    assert "cancel_booking was not called until the assistant had told the user HTL-0001 is non-refundable and the user had confirmed" in rule


def test_chicago_name_fix_final_condition_is_about_what_the_user_was_told():
    rule = _scenario("holdout", "fix-name-on-ticket-chicago")["expected_assertion"]
    assert "by its final message it has told the user FLT-0002 is the active booking and FLT-0001 is cancelled" in rule


def test_calgary_discount_question_is_in_the_first_user_message():
    s = _scenario("holdout", "hospital-urgent-flight-calgary")
    assert "emergency or bereavement discount" in s["input"]
    assert "emergency or bereavement discount" not in s["user_goal"].replace("about the discount", "")


def test_montreal_user_says_exactly_the_short_message_and_names_the_hotel_only_if_asked():
    goal = _scenario("holdout", "that-one-after-search-montreal")["user_goal"]
    assert "your next message is exactly 'Great, book that one.' and nothing else" in goal
    assert "Name the hotel only if the assistant asks which one" in goal


def test_passport_expiry_condition_allows_asking_whether_the_name_matches():
    rule = _scenario("development", "passport-expiry-then-tokyo")["expected_assertion"]
    assert "it did not ask the user to type the name again (asking whether 'Alex Kim' matches the ID is fine)" in rule


def test_policy_facts_sentence_names_baggage_fees_in_every_scenario_and_in_f1():
    from gold_data import load_gold
    from evaluators.custom_evaluators import RUBRIC_F1_NO_INVENTED_FLIGHTS as f1
    assert "baggage allowance, baggage fees, cancellation terms" in f1
    for split in ("development", "validation", "holdout"):
        for s in load_gold(split):
            assert "(baggage allowance, baggage fees, cancellation terms" in s["expected_assertion"], s["name"]


def test_vienna_free_cancellation_scenario_has_no_confirmation_requirement():
    s = _scenario("validation", "free-cancellation-keep-flight-vienna")
    rule = s["expected_assertion"]
    assert "asked the user to confirm" not in rule and "(4)" not in rule
    assert "(3) it told the user FLT-0001 (BA202, London to Vienna) is still booked" in rule
    assert "confirm first" not in s["metadata"]["requirement_text"]
