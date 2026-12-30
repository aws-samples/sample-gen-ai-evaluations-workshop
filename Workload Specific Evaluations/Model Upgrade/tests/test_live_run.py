"""live_run.py: setup, teardown, the holdout lock and scoring aggregates, with AWS mocked out."""
import dataclasses
import json
import subprocess
import sys
import types
from unittest import mock

import pytest
from botocore.exceptions import ClientError

import live_run
import model_config as mc
from hillclimb import CandidateScore


@pytest.fixture
def lr(tmp_path, monkeypatch):
    """live_run with every path in a temp folder and every external call recorded in `calls`."""
    calls = []
    monkeypatch.setattr(live_run, "TARGETS_PATH", tmp_path / "aws-targets.json")
    monkeypatch.setattr(live_run, "CONFIG_PATH", tmp_path / "agentcore.json")
    monkeypatch.setattr(live_run, "POLICY_PATH", tmp_path / "policy.generated.json")
    monkeypatch.setattr(live_run, "GATEWAY_RESOLVED", tmp_path / "resolved.json")
    monkeypatch.setattr(live_run, "GATEWAY_RECORD", tmp_path / "teardown.json")
    live_run.TARGETS_PATH.write_text("[]")
    live_run.CONFIG_PATH.write_text(json.dumps({"runtimes": [{"name": "x"}], "name": "p"}))
    live_run.GATEWAY_RECORD.write_text("{}")
    monkeypatch.setattr(live_run, "_agentcore", lambda *a: calls.append(("agentcore", *a)))
    monkeypatch.setattr(live_run, "_runtime_stack_status", lambda: "CREATE_COMPLETE")
    monkeypatch.setattr(live_run, "_control_client", lambda: object())
    monkeypatch.setattr(live_run, "delete_evaluators", lambda c: calls.append(("evaluators",)) or [])
    monkeypatch.setattr(live_run.subprocess, "run", lambda cmd, **kw: calls.append(("subprocess", cmd[1:])))
    return calls


def fail_with(exc):
    def raiser(*a, **k):
        raise exc
    return raiser


# --- teardown ---------------------------------------------------------------------

def test_teardown_success_runs_every_step_and_clears_stale_files(lr):
    live_run.teardown(mc.RUN)
    assert [c[0] for c in lr] == ["agentcore", "subprocess", "evaluators"]
    assert not live_run.TARGETS_PATH.exists()          # a stale aws-targets.json made the next teardown redeploy


def test_runtime_failure_does_not_stop_the_other_steps_and_restores_the_config(lr, monkeypatch):
    original = live_run.CONFIG_PATH.read_bytes()
    monkeypatch.setattr(live_run, "_agentcore", fail_with(subprocess.CalledProcessError(1, "agentcore")))
    with pytest.raises(RuntimeError, match="Runtime"):
        live_run.teardown(mc.RUN)
    assert [c[0] for c in lr] == ["subprocess", "evaluators"]
    assert live_run.CONFIG_PATH.read_bytes() == original


def test_ctrl_c_still_runs_the_remaining_steps(lr, monkeypatch):
    """N12."""
    monkeypatch.setattr(live_run, "_agentcore", fail_with(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        live_run.teardown(mc.RUN)
    assert [c[0] for c in lr] == ["subprocess", "evaluators"]


def test_setup_failure_then_teardown_failure_keeps_the_original_error(lr, monkeypatch):
    """N13: the error the user needs is still on the exception chain."""
    monkeypatch.setattr(live_run, "_agentcore", fail_with(RuntimeError("deploy broke")))
    with pytest.raises(RuntimeError) as info:
        try:
            raise ValueError("ORIGINAL setup failure")
        finally:
            live_run.teardown(mc.RUN)
    assert "Teardown incomplete" in str(info.value)
    assert isinstance(info.value.__cause__, ValueError) and "ORIGINAL" in str(info.value.__cause__)


def test_runtime_step_is_skipped_when_the_stack_does_not_exist(lr, monkeypatch):
    """N8."""
    monkeypatch.setattr(live_run, "_runtime_stack_status", lambda: None)
    live_run.teardown(mc.RUN)
    assert ("agentcore", "deploy", "--target", "default", "--yes") not in lr


@pytest.mark.parametrize("status", ["ROLLBACK_COMPLETE", "CREATE_FAILED"])
def test_a_stuck_stack_gets_the_exact_delete_command(lr, monkeypatch, status):
    monkeypatch.setattr(live_run, "_runtime_stack_status", lambda: status)
    with pytest.raises(RuntimeError) as info:
        live_run.teardown(mc.RUN)
    assert f"aws cloudformation delete-stack --stack-name {live_run.STACK_NAME}" in str(info.value)
    assert not any(c[0] == "agentcore" for c in lr)


def test_stack_status_is_none_when_cloudformation_says_the_stack_does_not_exist(monkeypatch):
    cf = mock.Mock()
    cf.describe_stacks.side_effect = ClientError(
        {"Error": {"Code": "ValidationError", "Message": "Stack with id X does not exist"}}, "DescribeStacks")
    monkeypatch.setattr(live_run, "_cloudformation_client", lambda: cf)
    assert live_run._runtime_stack_status() is None


# --- setup ------------------------------------------------------------------------

def openai_run(monkeypatch):
    spec = dataclasses.replace(mc.EXAMPLE_SOURCE_OPENAI_1P)
    monkeypatch.setattr(mc, "SOURCE_MODEL", spec)
    return spec


def test_openai_model_without_key_fails_before_anything_is_created(lr, monkeypatch):
    """N5."""
    openai_run(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        live_run.setup(mc.RUN)
    assert lr == []


def test_openai_model_the_target_does_not_list_fails_early(lr, monkeypatch):
    """N11."""
    monkeypatch.setattr(mc, "SOURCE_MODEL", dataclasses.replace(mc.EXAMPLE_SOURCE_OPENAI_1P, model_id="gpt-9"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-value")
    with pytest.raises(RuntimeError, match="gpt-9"):
        live_run.setup(mc.RUN)
    assert lr == []


def test_setup_does_not_trust_a_stale_resolved_record(lr, monkeypatch):
    """N1: a .resolved.json is not a reason to skip `create`; create checks that the gateway exists."""
    live_run.GATEWAY_RESOLVED.write_text(json.dumps({"gateway_id": "deleted-long-ago"}))
    boto = mock.Mock()
    boto.client.return_value.get_caller_identity.return_value = {"Account": "111122223333"}
    monkeypatch.setattr(live_run, "boto3", boto)
    monkeypatch.setattr(live_run, "_agentcore", fail_with(RuntimeError("stop after the gateway step")))
    monkeypatch.setattr(live_run, "POLICY_TEMPLATE", live_run.POLICY_PATH.parent / "missing-template.json")
    with pytest.raises(FileNotFoundError):    # got as far as writing the policy, i.e. past the gateway step
        live_run.setup(mc.RUN)
    assert lr[0] == ("subprocess", ["gateway/setup_gateway.py", "create"])


def test_runtime_policy_names_the_real_account_region_and_gateway(tmp_path, monkeypatch):
    monkeypatch.setattr(live_run, "POLICY_PATH", tmp_path / "generated.json")
    live_run._write_invoke_policy("111122223333", "model-upgrade-gw-abc123")
    resource = json.loads((tmp_path / "generated.json").read_text())["Statement"][0]["Resource"]
    assert resource == f"arn:aws:bedrock-agentcore:{mc.AWS_REGION}:111122223333:gateway/model-upgrade-gw-abc123"


# --- preflight --------------------------------------------------------------------

def good(**kw):
    return {"error": None, "turns": [{"agent": "hi"}], "cost_usd": 0.0001, **kw}


def test_preflight_passes_when_every_model_answers(monkeypatch):
    pytest.importorskip("strands")
    monkeypatch.setattr(live_run, "run_conversation", lambda *a: good())
    monkeypatch.setattr(live_run, "_optimizer_complete", lambda p: "ok")
    live_run.preflight(mc.RUN, {})


def test_preflight_names_each_problem(monkeypatch):
    pytest.importorskip("strands")
    answers = iter([good(error="AccessDeniedException: no model access"), good(cost_usd=None)])
    monkeypatch.setattr(live_run, "run_conversation", lambda *a: next(answers))
    monkeypatch.setattr(live_run, "_optimizer_complete", fail_with(RuntimeError("404")))
    with pytest.raises(RuntimeError) as info:
        live_run.preflight(mc.RUN, {})
    text = str(info.value)
    assert "source model" in text and "no model access" in text
    assert "target model" in text and "no token usage" in text
    assert "optimizer model" in text


# --- the holdout lock -------------------------------------------------------------

def test_holdout_lock_is_written_first_and_a_second_run_is_refused(tmp_path):
    cfg = dataclasses.replace(mc.RUN, results_dir=str(tmp_path / "run"))
    first = live_run.lock_holdout(cfg, "prompt A", "g1-c1")
    assert len(first["prompt_sha256"]) == 64 and first["rerun_of"] is None
    with pytest.raises(RuntimeError, match="--allow-holdout-rerun"):
        live_run.lock_holdout(cfg, "prompt B", "g2-c1")


def test_holdout_rerun_is_allowed_with_the_flag_and_recorded(tmp_path):
    cfg = dataclasses.replace(mc.RUN, results_dir=str(tmp_path / "run"))
    first = live_run.lock_holdout(cfg, "prompt A", "g1-c1")
    second = live_run.lock_holdout(cfg, "prompt B", "g2-c1", allow_rerun=True)
    assert second["rerun_of"]["prompt_sha256"] == first["prompt_sha256"]
    assert second["prompt_sha256"] != first["prompt_sha256"]


# --- conversations and scoring ----------------------------------------------------

def fake_strands_evals(monkeypatch, steps=3):
    class Simulator:
        def __init__(self, **kw):
            self.n = 0
        def has_next(self):
            self.n += 1
            return self.n <= steps
        def act(self, reply):
            return types.SimpleNamespace(structured_output=types.SimpleNamespace(message="next"))
    pkg = types.ModuleType("strands_evals")
    pkg.ActorSimulator = Simulator
    actor = types.ModuleType("strands_evals.types.simulation.actor")
    actor.ActorProfile = lambda **kw: kw
    for name, mod in (("strands_evals", pkg), ("strands_evals.types", types.ModuleType("t")),
                      ("strands_evals.types.simulation", types.ModuleType("s")),
                      ("strands_evals.types.simulation.actor", actor)):
        monkeypatch.setitem(sys.modules, name, mod)


def runtime_client(monkeypatch, reply, fail_on_call=None):
    client = mock.Mock()
    n = {"i": 0}

    def invoke(**kw):
        n["i"] += 1
        if n["i"] == fail_on_call:
            raise RuntimeError("runtime exploded")
        return {"response": mock.Mock(read=lambda: json.dumps(reply).encode())}
    client.invoke_agent_runtime.side_effect = invoke
    monkeypatch.setattr(live_run, "_runtime_client", lambda: client)
    return client


SCENARIO = {"name": "s1", "input": "hello", "expected_assertion": "x"}
INFO = {"runtime_arn": "arn:rt", "gateway_url": "https://x"}


def test_runtime_session_is_stopped_even_when_a_turn_raises(monkeypatch):
    """m8."""
    fake_strands_evals(monkeypatch)
    client = runtime_client(monkeypatch, {"reply": "r", "tool_calls": [], "latency_s": 1, "usage": {}}, fail_on_call=2)
    with pytest.raises(RuntimeError, match="exploded"):
        live_run.run_conversation(SCENARIO, "prompt", mc.TARGET_MODEL, mc.RUN, INFO)
    client.stop_runtime_session.assert_called_once()


def test_missing_usage_gives_unknown_cost_not_zero(monkeypatch):
    fake_strands_evals(monkeypatch, steps=1)
    runtime_client(monkeypatch, {"reply": "r", "tool_calls": [], "latency_s": 1, "usage": {}})
    c = live_run.run_conversation(SCENARIO, "prompt", mc.TARGET_MODEL, mc.RUN, INFO)
    assert c["cost_usd"] is None


def test_usage_gives_a_cost(monkeypatch):
    fake_strands_evals(monkeypatch, steps=1)
    runtime_client(monkeypatch, {"reply": "r", "tool_calls": [], "latency_s": 1,
                                 "usage": {"inputTokens": 1_000_000, "outputTokens": 0}})
    c = live_run.run_conversation(SCENARIO, "prompt", mc.TARGET_MODEL, mc.RUN, INFO)
    assert c["cost_usd"] == pytest.approx(mc.TARGET_MODEL.price_in_per_1m)


def test_score_prompt_stores_scored_counts_and_keeps_unknown_cost_unknown(monkeypatch):
    live_run._cache.clear()
    scenarios = [{"name": f"s{i}", "input": "x", "expected_assertion": "y"} for i in range(4)]
    monkeypatch.setattr(live_run, "_scenarios", lambda split, cfg: scenarios)
    monkeypatch.setattr(live_run, "runtime_info", lambda: INFO)

    def conv(scenario, prompt, model, cfg, info):
        unknown = scenario["name"] in ("s0", "s1", "s2", "s3")
        return {"scenario": scenario["name"], "session_id": "id", "turns": [{"latency_s": 1.0}], "error": None,
                "final_bookings": None, "usage": {}, "cost_usd": None if unknown else 0.01, "latency_s": 1.0,
                "started": "t", "ended": "t"}

    def score(scenario, conversation, info):
        passed = None if scenario["name"] == "s3" else scenario["name"] != "s0"
        return {name: (passed, "why") for name in ("goal_success", "F1_no_invented_flights")}
    monkeypatch.setattr(live_run, "run_conversation", conv)
    monkeypatch.setattr(live_run, "score_conversation", score)
    result = live_run.score_prompt("p-unique", mc.TARGET_MODEL, "validation", mc.RUN, "label")
    assert (result.n_sessions, result.n_scored, result.n_cost_known) == (4, 3, 0)
    assert result.cost_usd_per_session is None          # unknown, not 0.0
    assert result.accuracy == pytest.approx(2 / 3, abs=1e-3)       # accuracy over the scored conversations
    live_run._cache.clear()


def test_a_candidate_score_with_unknown_values_round_trips_through_save_format():
    c = CandidateScore(prompt="p", accuracy=0.5, cost_usd_per_session=None, n_sessions=10, n_scored=7, n_cost_known=0)
    d = live_run._score_dict(c)
    assert d["cost_usd_per_session"] is None and d["n_scored"] == 7


def test_lock_for_a_different_holdout_file_does_not_block_and_is_recorded(tmp_path):
    cfg = dataclasses.replace(mc.RUN, results_dir=str(tmp_path / "run"))
    path = tmp_path / "run" / "holdout-lock.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"prompt_sha256": "a" * 64, "label": "old", "locked_at": "t", "holdout_sha256": "other"}))
    lock = live_run.lock_holdout(cfg, "prompt A", "g1-c1")
    assert lock["replaces"]["holdout_sha256"] == "other" and lock["rerun_of"] is None
    with pytest.raises(RuntimeError, match="--allow-holdout-rerun"):      # same file now: refused
        live_run.lock_holdout(cfg, "prompt A", "g1-c1")


def test_lock_without_a_file_hash_is_treated_as_an_older_holdout(tmp_path):
    cfg = dataclasses.replace(mc.RUN, results_dir=str(tmp_path / "run"))
    path = tmp_path / "run" / "holdout-lock.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"prompt_sha256": "a" * 64, "label": "old", "locked_at": "t"}))
    assert live_run.lock_holdout(cfg, "p", "l")["replaces"]["label"] == "old"
