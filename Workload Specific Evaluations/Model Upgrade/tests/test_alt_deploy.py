"""The alternative harness's run setting, deploy records and teardown, with AWS mocked out."""
import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
from botocore.exceptions import ClientError

import live_run
import model_config as mc

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
from agent_alt import deploy  # noqa: E402

RECORD = {"bucket": "b", "role": "r", "runtime_id": "rt-1", "runtime_arn": "arn:rt-1", "runtime_name": "TravelAgentAlt"}


def not_found(code="ResourceNotFoundException"):
    return ClientError({"Error": {"Code": code, "Message": "gone"}}, "Op")


@pytest.fixture
def aws(tmp_path, monkeypatch):
    """deploy.py with its record in a temp folder and every AWS client a recorder. `calls` lists what was deleted, in order."""
    calls = []
    monkeypatch.setattr(deploy, "RECORD_PATH", tmp_path / ".deployed.json")
    monkeypatch.setattr(deploy.time, "sleep", lambda s: None)
    control, iam, s3 = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
    control.delete_agent_runtime.side_effect = lambda **k: calls.append("runtime")
    control.get_agent_runtime.side_effect = not_found()                  # gone as soon as it is looked at
    control.list_agent_runtime_endpoints.return_value = {"runtimeEndpoints": [{"name": "DEFAULT"}]}
    iam.list_role_policies.return_value = {"PolicyNames": ["alt-runtime"]}
    iam.delete_role.side_effect = lambda **k: calls.append("role")
    bucket = mock.MagicMock()
    bucket.delete.side_effect = lambda: calls.append("bucket")
    monkeypatch.setattr(deploy, "_clients", lambda: (control, iam, s3))
    monkeypatch.setattr(deploy.boto3, "client", lambda *a, **k: mock.MagicMock())
    monkeypatch.setattr(deploy.boto3, "resource", lambda *a, **k: mock.MagicMock(Bucket=lambda name: bucket))
    return types_ns(calls=calls, control=control, iam=iam, bucket=bucket)


def types_ns(**kw):
    return types.SimpleNamespace(**kw)


def test_the_default_harness_is_the_default_and_other_values_are_refused():
    assert mc.RUN.harness == "strands" and mc.RunConfig().harness == "strands"
    assert mc.RunConfig(harness="codex").harness == "codex"
    with pytest.raises(ValueError, match="strands, codex"):
        mc.RunConfig(harness="Codex ")
    with pytest.raises(ValueError):
        __import__("dataclasses").replace(mc.RUN, harness="other")


def test_teardown_removes_runtime_then_role_then_bucket_and_a_second_run_does_nothing(aws):
    deploy._save(dict(RECORD))
    assert deploy.teardown() == ["Runtime", "IAM role", "S3 bucket"]
    assert aws.calls == ["runtime", "role", "bucket"]
    assert not deploy.RECORD_PATH.exists()
    aws.calls.clear()
    assert deploy.teardown() == [] and aws.calls == []


def test_teardown_deletes_only_what_was_recorded(aws):
    deploy._save({"bucket": "b"})                    # a deploy that failed right after creating the bucket
    assert deploy.teardown() == ["S3 bucket"]
    assert aws.calls == ["bucket"]
    aws.iam.delete_role.assert_not_called()
    aws.control.delete_agent_runtime.assert_not_called()


def test_a_failing_step_does_not_stop_the_others_and_a_retry_finishes_it(aws):
    deploy._save(dict(RECORD))
    aws.control.delete_agent_runtime.side_effect = not_found("AccessDeniedException")
    with pytest.raises(RuntimeError, match="Runtime"):
        deploy.teardown()
    assert aws.calls == ["role", "bucket"]
    assert set(json.loads(deploy.RECORD_PATH.read_text())) == {"runtime_id", "runtime_arn", "runtime_name"}   # kept for the retry
    aws.control.delete_agent_runtime.side_effect = lambda **k: aws.calls.append("runtime")
    assert deploy.teardown() == ["Runtime"]
    assert not deploy.RECORD_PATH.exists()


def test_resources_that_are_already_gone_count_as_removed(aws):
    deploy._save(dict(RECORD))
    aws.control.delete_agent_runtime.side_effect = not_found()
    aws.iam.delete_role.side_effect = not_found("NoSuchEntity")
    aws.bucket.delete.side_effect = not_found("NoSuchBucket")
    assert deploy.teardown() == ["Runtime", "IAM role", "S3 bucket"]


def test_an_existing_role_that_this_module_did_not_create_is_refused(aws):
    class Exists(Exception):
        pass
    aws.iam.exceptions.EntityAlreadyExistsException = Exists
    aws.iam.create_role.side_effect = Exists()
    aws.iam.get_role.return_value = {"Role": {"Arn": "arn", "Tags": []}}
    with pytest.raises(RuntimeError, match="not created by this module"):
        deploy._ensure_role(aws.iam, "123456789012", "gw-1", "b", {})
    aws.iam.put_role_policy.assert_not_called()


def test_the_runtime_role_may_invoke_only_the_modules_gateway():
    statements = deploy._role_policy("123456789012", "gw-1", "bucket-1")["Statement"]
    invoke = [s for s in statements if s["Action"] == "bedrock-agentcore:InvokeGateway"]
    assert [s["Resource"] for s in invoke] == [f"arn:aws:bedrock-agentcore:{mc.AWS_REGION}:123456789012:gateway/gw-1"]
    assert not [s for s in statements if "bedrock:InvokeModel" in str(s["Action"])]


def test_live_run_teardown_removes_the_alternative_runtime_first_and_still_runs_the_rest(tmp_path, monkeypatch):
    calls = []
    for name, value in {"TARGETS_PATH": tmp_path / "t.json", "CONFIG_PATH": tmp_path / "c.json", "POLICY_PATH": tmp_path / "p.json",
                        "GATEWAY_RESOLVED": tmp_path / "r.json", "GATEWAY_RECORD": tmp_path / "g.json"}.items():
        monkeypatch.setattr(live_run, name, value)
    live_run.TARGETS_PATH.write_text("[]")
    live_run.CONFIG_PATH.write_text(json.dumps({"runtimes": [{"name": "x"}]}))
    live_run.GATEWAY_RECORD.write_text("{}")
    monkeypatch.setattr(live_run, "_agentcore", lambda *a: calls.append("runtime"))
    monkeypatch.setattr(live_run, "_runtime_stack_status", lambda: "CREATE_COMPLETE")
    monkeypatch.setattr(live_run, "_control_client", lambda: object())
    monkeypatch.setattr(live_run, "delete_evaluators", lambda c: calls.append("evaluators") or [])
    monkeypatch.setattr(live_run.subprocess, "run", lambda cmd, **kw: calls.append("gateway"))
    monkeypatch.setattr(deploy, "teardown", lambda: calls.append("alt") or (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="Alternative runtime"):
        live_run.teardown(mc.RunConfig(harness="codex"))
    assert calls == ["alt", "runtime", "gateway", "evaluators"]


def test_runtime_info_for_the_alternative_harness_comes_from_its_record(aws, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="not deployed"):
        deploy.runtime_info()
    deploy._save(dict(RECORD))
    assert deploy.runtime_info() == {"runtime_arn": "arn:rt-1", "runtime_id": "rt-1"}
    state = tmp_path / "state.json"
    state.write_text("{}")
    resolved = tmp_path / "resolved.json"
    resolved.write_text(json.dumps({"inference_base_url": "https://g/inference/v1"}))
    monkeypatch.setattr(live_run, "STATE_PATH", state)
    monkeypatch.setattr(live_run, "GATEWAY_RESOLVED", resolved)
    assert live_run.runtime_info("codex") == {"runtime_arn": "arn:rt-1", "runtime_id": "rt-1", "gateway_url": "https://g/inference/v1"}


def test_a_conversation_from_one_harness_is_not_reused_for_the_other(monkeypatch):
    live_run._cache.clear()
    ran = []
    monkeypatch.setattr(live_run, "run_conversation", lambda *a: ran.append(a[3].harness) or {"turns": []})
    spec = types.SimpleNamespace(gateway_model="m")
    for harness in ("strands", "codex"):
        key, conversation = live_run._converse(({"name": "s"}, "p", spec, "development", mc.RunConfig(harness=harness), {}, ""))
        live_run._cache[key] = {"stored": harness}
    assert ran == ["strands", "codex"]
    assert live_run._converse(({"name": "s"}, "p", spec, "development", mc.RunConfig(harness="codex"), {}, ""))[1] is None
    live_run._cache.clear()


def test_a_trace_is_incomplete_while_a_span_is_missing_its_log_record():
    agent = {"spanId": "a", "name": "invoke_agent X", "attributes": {"gen_ai.operation.name": "invoke_agent"}}
    tool = {"spanId": "t", "name": "execute_tool y", "attributes": {"gen_ai.operation.name": "execute_tool"}}
    log = lambda span_id: {"spanId": span_id, "body": {}}  # noqa: E731
    assert live_run._spans_without_log_event([agent, tool, log("a")]) == [tool]
    assert live_run._spans_without_log_event([agent, tool, log("a"), log("t")]) == []
