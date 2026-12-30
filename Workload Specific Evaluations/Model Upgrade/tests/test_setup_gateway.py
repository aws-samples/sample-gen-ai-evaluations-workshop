"""gateway/setup_gateway.py against mocked AWS clients."""
import json
from unittest import mock

import pytest

from conftest import client_error

OWNER = {"Key": "created-by", "Value": "model-upgrade-module"}
FULL = {"gateway_id": "gw1", "bedrock_target_id": "t1", "openai_target_id": "t2",
        "credential_provider_name": "model-upgrade-openai-key", "role_name": "model-upgrade-gateway-role"}


def fakes(sg, monkeypatch, owned=True, **overrides):
    """Mock control-plane and IAM clients where every call succeeds, unless overridden."""
    acc, iam = mock.Mock(), mock.Mock()
    acc.list_gateway_targets.return_value = {"items": []}
    iam.get_role.return_value = {"Role": {"Arn": "arn:role", "Tags": [OWNER] if owned else []}}
    iam.list_role_policies.return_value = {"PolicyNames": ["bedrock-invoke"]}
    iam.create_role.return_value = {"Role": {"Arn": "arn:role"}}
    for dotted, effect in overrides.items():
        client, method = dotted.split("__")
        getattr({"acc": acc, "iam": iam}[client], method).side_effect = effect
    monkeypatch.setattr(sg, "acc", acc)
    monkeypatch.setattr(sg, "iam", iam)
    monkeypatch.setattr(sg, "_account", lambda: "111122223333")
    return acc, iam


def start(sg, manifest=FULL):
    sg.TEARDOWN_PATH.write_text(json.dumps(manifest))
    sg.RESOLVED_PATH.write_text("{}")


def run_teardown(sg):
    try:
        sg.teardown()
        return 0
    except SystemExit as e:
        return e.code or 1


# --- teardown ---------------------------------------------------------------------

def test_teardown_success_removes_everything(sg, monkeypatch):
    acc, iam = fakes(sg, monkeypatch)
    start(sg)
    assert run_teardown(sg) == 0
    acc.delete_gateway.assert_called_once()
    iam.delete_role.assert_called_once()
    assert not sg.TEARDOWN_PATH.exists() and not sg.RESOLVED_PATH.exists()


def test_teardown_gateway_keeps_failing_keeps_the_record(sg, monkeypatch):
    fakes(sg, monkeypatch, acc__delete_gateway=client_error("ConflictException"))
    start(sg)
    code = run_teardown(sg)
    assert code != 0 and "gateway gw1" in str(code)
    assert json.loads(sg.TEARDOWN_PATH.read_text())["gateway_id"] == "gw1"
    assert sg.RESOLVED_PATH.exists()          # the gateway is still there, so its description stays


def test_teardown_repeated_after_failure_finishes(sg, monkeypatch):
    fakes(sg, monkeypatch, iam__delete_role=client_error("AccessDenied"))
    start(sg)
    assert run_teardown(sg) != 0
    left = json.loads(sg.TEARDOWN_PATH.read_text())
    assert left == {"role_name": "model-upgrade-gateway-role"}      # only what is still needed
    fakes(sg, monkeypatch)                                           # permission is back
    assert run_teardown(sg) == 0
    assert not sg.TEARDOWN_PATH.exists()


def test_teardown_everything_already_deleted_counts_as_done(sg, monkeypatch):
    gone = client_error("ResourceNotFoundException")
    fakes(sg, monkeypatch, acc__delete_gateway_target=gone, acc__list_gateway_targets=gone,
          acc__delete_api_key_credential_provider=gone, iam__get_role=client_error("NoSuchEntity"))
    start(sg)
    assert run_teardown(sg) == 0
    assert not sg.TEARDOWN_PATH.exists() and not sg.RESOLVED_PATH.exists()


def test_resolved_json_goes_as_soon_as_the_gateway_is_gone(sg, monkeypatch):
    """N1: a later failure (role delete denied) must not leave a record of a deleted gateway."""
    fakes(sg, monkeypatch, iam__delete_role=client_error("AccessDenied"))
    start(sg)
    run_teardown(sg)
    assert not sg.RESOLVED_PATH.exists()
    assert "gateway_id" not in json.loads(sg.TEARDOWN_PATH.read_text())


def test_target_already_deleting_is_not_a_failure(sg, monkeypatch):
    """N6: a second delete of a target that is DELETING answers ValidationException."""
    acc, _ = fakes(sg, monkeypatch, acc__delete_gateway_target=client_error("ValidationException"))
    acc.get_gateway_target.return_value = {"status": "DELETING"}
    start(sg)
    assert run_teardown(sg) == 0


def test_target_validation_error_that_is_not_deleting_still_fails(sg, monkeypatch):
    acc, _ = fakes(sg, monkeypatch, acc__delete_gateway_target=client_error("ValidationException"))
    acc.get_gateway_target.return_value = {"status": "READY"}
    start(sg)
    assert run_teardown(sg) != 0


def test_teardown_never_deletes_a_role_it_did_not_create(sg, monkeypatch):
    """N3: no created-by tag, no delete."""
    _, iam = fakes(sg, monkeypatch, owned=False)
    start(sg)
    assert run_teardown(sg) == 0
    iam.delete_role.assert_not_called()
    iam.delete_role_policy.assert_not_called()


# --- the role ---------------------------------------------------------------------

def test_existing_role_without_our_tag_is_left_alone(sg, monkeypatch):
    _, iam = fakes(sg, monkeypatch, owned=False, iam__create_role=client_error("EntityAlreadyExists"))
    with pytest.raises(SystemExit):
        sg._ensure_role()
    iam.put_role_policy.assert_not_called()
    iam.update_assume_role_policy.assert_not_called()
    assert not sg.TEARDOWN_PATH.exists()


def test_existing_role_with_our_tag_is_refreshed_and_recorded(sg, monkeypatch):
    _, iam = fakes(sg, monkeypatch, iam__create_role=client_error("EntityAlreadyExists"))
    sg._ensure_role()
    iam.put_role_policy.assert_called_once()
    assert json.loads(sg.TEARDOWN_PATH.read_text())["role_name"] == sg.ROLE_NAME


def test_role_is_tagged_and_recorded_before_policies_are_put(sg, monkeypatch):
    """N3 and N7: if putting a policy fails, teardown still knows about the role."""
    _, iam = fakes(sg, monkeypatch, iam__put_role_policy=client_error("ThrottlingException"))
    with pytest.raises(Exception):
        sg._ensure_role()
    assert iam.create_role.call_args.kwargs["Tags"] == [OWNER]
    assert json.loads(sg.TEARDOWN_PATH.read_text())["role_name"] == sg.ROLE_NAME


def test_api_key_policy_only_with_openai(sg, monkeypatch):
    """N2: a Bedrock-only role gets no API-key permissions."""
    _, iam = fakes(sg, monkeypatch)
    sg._ensure_role(with_api_key=False)
    assert [c.kwargs["PolicyName"] for c in iam.put_role_policy.call_args_list] == ["bedrock-invoke"]
    iam.put_role_policy.reset_mock()
    sg._put_role_policies("111122223333", with_api_key=True)
    assert [c.kwargs["PolicyName"] for c in iam.put_role_policy.call_args_list] == ["bedrock-invoke", "api-key-targets"]


def test_policies_are_scoped(sg):
    account = "111122223333"
    secret = sg._api_key_policy(account)["Statement"][2]["Resource"]
    assert secret == [f"arn:aws:secretsmanager:{sg.REGION}:{account}:secret:bedrock-agentcore-identity!default/apikey/model-upgrade-openai-key-*"]
    invoke = [s for s in sg._bedrock_policy(account)["Statement"] if s["Sid"] == "BedrockInvoke"][0]
    assert "*" not in invoke["Resource"]
    assert any("us.openai.gpt-6-luna" in arn for arn in invoke["Resource"])
    # found in a live run: the OpenAI models on Bedrock are invoked against the default project
    assert f"arn:aws:bedrock:{sg.REGION}:{account}:project/default" in invoke["Resource"]
    for statement in sg._api_key_policy(account)["Statement"]:
        assert "*" != statement["Resource"] and account in "".join(statement["Resource"])


def test_trust_policy_has_confused_deputy_conditions(sg):
    cond = sg._trust_policy("111122223333")["Statement"][0]["Condition"]
    assert cond["StringEquals"] == {"aws:SourceAccount": "111122223333"}
    assert cond["ArnLike"]["aws:SourceArn"] == f"arn:aws:bedrock-agentcore:{sg.REGION}:111122223333:gateway/model-upgrade-gw-*"


def test_region_comes_from_model_config(sg):
    assert sg.REGION == sg.mc.AWS_REGION


# --- create -----------------------------------------------------------------------

def test_openai_without_key_fails_before_any_resource(sg, monkeypatch):
    """N5."""
    acc, iam = fakes(sg, monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        sg.create(with_openai=True)
    assert acc.method_calls == [] and iam.method_calls == []


def test_stale_record_of_a_deleted_gateway_is_dropped_and_recreated(sg, monkeypatch):
    """N1: create must not trust a record whose gateway is gone."""
    acc, _ = fakes(sg, monkeypatch, acc__get_gateway=client_error("ResourceNotFoundException"))
    start(sg, {"gateway_id": "old", "bedrock_target_id": "t", "role_name": "model-upgrade-gateway-role"})
    assert sg._existing_gateway() is None
    assert not sg.RESOLVED_PATH.exists()
    assert "gateway_id" not in json.loads(sg.TEARDOWN_PATH.read_text())


def test_existing_gateway_is_kept(sg, monkeypatch):
    acc, _ = fakes(sg, monkeypatch)
    start(sg)
    sg.create(with_openai=False)
    acc.create_gateway.assert_not_called()


def test_existing_provider_that_is_not_ours_is_not_touched(sg, monkeypatch):
    """N10: not in our record means not ours."""
    acc, _ = fakes(sg, monkeypatch, acc__create_api_key_credential_provider=client_error("ConflictException"))
    acc.get_api_key_credential_provider.return_value = {"credentialProviderArn": "arn:cp"}
    with pytest.raises(SystemExit):
        sg._ensure_openai_key_provider("test-key-value")
    acc.update_api_key_credential_provider.assert_not_called()


def test_our_provider_gets_the_current_key_and_the_key_is_never_printed_or_saved(sg, monkeypatch, capsys):
    acc, _ = fakes(sg, monkeypatch, acc__create_api_key_credential_provider=client_error("ConflictException"))
    acc.get_api_key_credential_provider.return_value = {"credentialProviderArn": "arn:cp"}
    sg.TEARDOWN_PATH.write_text(json.dumps({"credential_provider_name": sg.OPENAI_KEY_NAME}))
    assert sg._ensure_openai_key_provider("test-key-value") == "arn:cp"
    assert acc.update_api_key_credential_provider.call_args.kwargs["apiKey"] == "test-key-value"
    out = capsys.readouterr()
    assert "test-key-value" not in out.out + out.err + sg.TEARDOWN_PATH.read_text()


def test_unrelated_provider_error_is_raised(sg, monkeypatch):
    fakes(sg, monkeypatch, acc__create_api_key_credential_provider=client_error("AccessDeniedException"))
    with pytest.raises(Exception) as info:
        sg._ensure_openai_key_provider("test-key-value")
    assert "AccessDenied" in str(info.value)


def test_create_waits_for_the_target_to_be_ready(sg, monkeypatch):
    acc, _ = fakes(sg, monkeypatch)
    acc.get_gateway_target.side_effect = [{"status": "CREATING"}, {"status": "READY"}]
    sg._wait_target_ready("gw", "t")
    assert acc.get_gateway_target.call_count == 2
    acc.get_gateway_target.side_effect = [{"status": "FAILED", "statusReasons": ["x"]}]
    with pytest.raises(RuntimeError, match="FAILED"):
        sg._wait_target_ready("gw", "t")
