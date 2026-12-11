"""Provision the single AgentCore Gateway and its inference provider targets, via boto3.

One gateway, one inference target per provider:
  - `bedrock` -> Amazon Bedrock, through the gateway IAM role. Always created.
  - `openai`  -> OpenAI first-party, API key from an AgentCore API-key credential
                 provider. Created with --with-openai (needs OPENAI_API_KEY).
  - Azure OpenAI: an example target config (target-azure-openai.json).
The source and target models can each be on any of these providers.

The agent (and the notebook) then talk to ONE endpoint and select the backend purely
by the request `model` field — model-based routing, the single-seam design.

Why boto3 and not the AgentCore CLI: the GA CLI's `add gateway-target` provisions
MCP/HTTP/Runtime targets only, not inference targets. The control-plane API
(`bedrock-agentcore-control`) does expose inference targets, and boto3 >= 1.43.119
carries it. The CLI is still used elsewhere in the module (Runtime deploy, custom
evaluators, `eval ondemand simulate`).

Usage:
    python gateway/setup_gateway.py create     # role + credential provider + gateway + 2 targets
    python gateway/setup_gateway.py endpoint    # print the resolved /inference/v1 base_url
    python gateway/setup_gateway.py status      # show gateway + target status
    python gateway/setup_gateway.py teardown    # delete everything this script created

Safe to run again: `create` keeps a gateway that exists and recreates one that is gone; `teardown`
treats anything already deleted as done.

Everything created is recorded in gateway/.teardown.json so `teardown` removes
exactly what `create` made, in reverse order, and nothing leaks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

GATEWAY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GATEWAY_DIR.parent))
import model_config as mc  # noqa: E402  (one Region and one model list for the whole module)

RESOLVED_PATH = GATEWAY_DIR / ".resolved.json"
TEARDOWN_PATH = GATEWAY_DIR / ".teardown.json"
OPENAI_TARGET = GATEWAY_DIR / "target-openai.json"
BEDROCK_TARGET = GATEWAY_DIR / "target-bedrock.json"

REGION = mc.AWS_REGION   # the one Region setting for the module (model_config.py)
GATEWAY_NAME = "model-upgrade-gw"
OPENAI_KEY_NAME = "model-upgrade-openai-key"
ROLE_NAME = "model-upgrade-gateway-role"
# Marks a role this module created. The script changes or deletes only roles that carry it,
# so a role of the same name that someone else made is never touched.
OWNER_TAG = {"Key": "created-by", "Value": "model-upgrade-module"}

acc = boto3.client("bedrock-agentcore-control", region_name=REGION)
iam = boto3.client("iam")


# --- teardown manifest ------------------------------------------------------
def _manifest() -> dict:
    return json.loads(TEARDOWN_PATH.read_text()) if TEARDOWN_PATH.exists() else {}


def _record(**kw) -> None:
    m = _manifest()
    m.update(kw)
    TEARDOWN_PATH.write_text(json.dumps(m, indent=2))


def _forget(*keys: str) -> None:
    """Drop entries from the manifest once the thing they name is gone."""
    m = _manifest()
    for k in keys:
        m.pop(k, None)
    TEARDOWN_PATH.write_text(json.dumps(m, indent=2))


def _save_resolved(**kw) -> None:
    cur = json.loads(RESOLVED_PATH.read_text()) if RESOLVED_PATH.exists() else {}
    cur.update(kw)
    RESOLVED_PATH.write_text(json.dumps(cur, indent=2))


def inference_base_url(gateway_url: str) -> str:
    # CreateGateway returns the MCP URL (`https://<id>.gateway...amazonaws.com/mcp`).
    # Inference is served from the gateway root, `/inference/v1`, not under `/mcp`.
    base = gateway_url.rstrip("/")
    if base.endswith("/mcp"):
        base = base[: -len("/mcp")]
    return base + "/inference/v1"


# --- IAM role ---------------------------------------------------------------
def _account() -> str:
    return boto3.client("sts").get_caller_identity()["Account"]


def _trust_policy(account: str) -> dict:
    """Only the AgentCore service, acting for a gateway of this module in this account, may assume the role."""
    return {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "bedrock-agentcore.amazonaws.com"},
            "Action": "sts:AssumeRole",
            "Condition": {
                "StringEquals": {"aws:SourceAccount": account},
                "ArnLike": {"aws:SourceArn": f"arn:aws:bedrock-agentcore:{REGION}:{account}:gateway/{GATEWAY_NAME}-*"},
            },
        }],
    }


def _bedrock_model_arns(account: str) -> list[str]:
    """ARNs of the Bedrock models this module sends through the Gateway (source, target, optimizer).
    A model id with a geo prefix (`us.`) is an inference profile: the profile in this account/Region
    plus the foundation model in any Region the profile routes to."""
    # The OpenAI models on Bedrock are called against the account's default Bedrock project
    # (seen in a live run: "not authorized to perform bedrock:InvokeModel on ...:project/default").
    arns: list[str] = [f"arn:aws:bedrock:{REGION}:{account}:project/default"]
    for spec in (mc.SOURCE_MODEL, mc.TARGET_MODEL, mc.OPTIMIZER_MODEL):
        if spec.provider != "bedrock":
            continue
        base = mc._without_geo_prefix(spec.model_id)
        if base != spec.model_id:
            arns += [f"arn:aws:bedrock:{REGION}:{account}:inference-profile/{spec.model_id}",
                     f"arn:aws:bedrock:*::foundation-model/{base}"]
        else:
            arns.append(f"arn:aws:bedrock:{REGION}::foundation-model/{spec.model_id}")
    return sorted(set(arns))


def _bedrock_policy(account: str) -> dict:
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                # The bedrock-runtime CONNECTOR uses the native Amazon Bedrock InvokeModel API
                # (the deprecation-safe path; we do NOT use the older bedrock-mantle endpoint).
                # Invocation is limited to the models in model_config.py. If you change a model
                # there, run `teardown` and `create` again so this list follows.
                "Sid": "BedrockInvoke",
                "Effect": "Allow",
                "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream",
                           "bedrock:Converse", "bedrock:ConverseStream"],
                "Resource": _bedrock_model_arns(account),
            },
            {
                # Read-only discovery: the connector lists models and profiles when a target
                # activates (ListFoundationModels, ListInferenceProfiles, ...). These calls do
                # not take a resource, so they need "*"; no write or management action.
                "Sid": "BedrockDiscovery",
                "Effect": "Allow",
                "Action": ["bedrock:List*", "bedrock:Get*"],
                "Resource": "*",
            },
        ],
    }


def _api_key_policy(account: str) -> dict:
    """Lets the gateway read the API key of the credential provider(s) this module creates
    (OpenAI). It gets a workload access token, then the key from the AgentCore token vault,
    which keeps it in a Secrets Manager secret it manages. Only attached when a target
    needs an API key. Scoped to this account, Region, and this module's provider names."""
    arn = f"arn:aws:bedrock-agentcore:{REGION}:{account}"
    workload = [f"{arn}:workload-identity-directory/default",
                f"{arn}:workload-identity-directory/default/workload-identity/{GATEWAY_NAME}-*"]
    providers = [OPENAI_KEY_NAME]
    return {
        "Version": "2012-10-17",
        "Statement": [
            {"Sid": "GetWorkloadAccessToken", "Effect": "Allow",
             "Action": ["bedrock-agentcore:GetWorkloadAccessToken"], "Resource": workload},
            {"Sid": "GetResourceApiKey", "Effect": "Allow",
             "Action": ["bedrock-agentcore:GetResourceApiKey"],
             "Resource": [f"{arn}:token-vault/default",
                          *[f"{arn}:token-vault/default/apikeycredentialprovider/{n}" for n in providers],
                          *workload]},
            # shortcut: the secret name pattern `<provider>-*` follows the documented
            # `bedrock-agentcore-identity!default/apikey/<provider>` naming; confirm it on the
            # first live run that uses an API-key target.
            {"Sid": "GetStoredApiKeySecret", "Effect": "Allow",
             "Action": ["secretsmanager:GetSecretValue"],
             "Resource": [f"arn:aws:secretsmanager:{REGION}:{account}:secret:"
                          f"bedrock-agentcore-identity!default/apikey/{n}-*" for n in providers]},
        ],
    }


def _put_role_policies(account: str, with_api_key: bool) -> None:
    iam.put_role_policy(RoleName=ROLE_NAME, PolicyName="bedrock-invoke",
                        PolicyDocument=json.dumps(_bedrock_policy(account)))
    if with_api_key:
        iam.put_role_policy(RoleName=ROLE_NAME, PolicyName="api-key-targets",
                            PolicyDocument=json.dumps(_api_key_policy(account)))


def _owned(role: dict) -> bool:
    return OWNER_TAG in (role.get("Tags") or [])


def _ensure_role(with_api_key: bool = False) -> str:
    account = _account()
    try:
        r = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(_trust_policy(account)),
            Description="Model Upgrade module: AgentCore Gateway inference role.",
            Tags=[OWNER_TAG],
        )
        _record(role_name=ROLE_NAME)   # written down before anything else can fail
        _put_role_policies(account, with_api_key)
        print(f"  created IAM role {ROLE_NAME}")
        time.sleep(10)  # let the role propagate before the gateway assumes it
        return r["Role"]["Arn"]
    except ClientError as e:
        if e.response["Error"]["Code"] != "EntityAlreadyExists":
            raise
    role = iam.get_role(RoleName=ROLE_NAME)["Role"]
    if not _owned(role):
        sys.exit(f"IAM role {ROLE_NAME} already exists and was not created by this module (it has no "
                 f"{OWNER_TAG['Key']}={OWNER_TAG['Value']} tag), so it is left alone. Delete or rename it "
                 "if it is yours to remove, then run create again.")
    _record(role_name=ROLE_NAME)
    iam.update_assume_role_policy(RoleName=ROLE_NAME, PolicyDocument=json.dumps(_trust_policy(account)))
    _put_role_policies(account, with_api_key)
    print(f"  reusing IAM role {ROLE_NAME} (created by this module; policies refreshed)")
    return role["Arn"]


def _load_target(path: Path) -> dict:
    data = json.loads(path.read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _wait_ready(gateway_id: str, timeout: int = 180) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        g = acc.get_gateway(gatewayIdentifier=gateway_id)
        status = g["status"]
        if status == "READY":
            return status
        if status in ("FAILED", "UPDATE_UNSUCCESSFUL"):
            raise RuntimeError(f"gateway {gateway_id} status {status}: {g.get('statusReasons')}")
        time.sleep(5)
    raise TimeoutError(f"gateway {gateway_id} not READY within {timeout}s")


def _require_openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("The OpenAI first-party target needs OPENAI_API_KEY set (it is stored in the "
                 "credential provider, never in a file). Nothing was created.")
    return key


def openai_models() -> set[str]:
    """Model ids the OpenAI target in target-openai.json can serve."""
    cfg = _load_target(OPENAI_TARGET)["targetConfiguration"]["inference"]["provider"]["operations"]
    return {m["model"] for op in cfg for m in op["models"]}


def _existing_gateway() -> str | None:
    """The recorded gateway id if that gateway still exists. A record of a gateway that is
    gone (a teardown that stopped halfway) is dropped, so create starts clean."""
    gid = _manifest().get("gateway_id")
    if not gid:
        RESOLVED_PATH.unlink(missing_ok=True)
        return None
    try:
        acc.get_gateway(gatewayIdentifier=gid)
        return gid
    except ClientError as e:
        if e.response["Error"]["Code"] not in _GONE:
            raise
    print(f"  the recorded gateway {gid} no longer exists; starting clean")
    _forget("gateway_id", "bedrock_target_id", "openai_target_id")
    RESOLVED_PATH.unlink(missing_ok=True)
    return None


def _wait_target_ready(gateway_id: str, target_id: str, timeout: int = 180) -> None:
    """A target answers 404 ("model not found on any target") until it is READY, and cannot be deleted while CREATING."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        t = acc.get_gateway_target(gatewayIdentifier=gateway_id, targetId=target_id)
        if t["status"] == "READY":
            return
        if t["status"] in ("FAILED", "UPDATE_UNSUCCESSFUL"):
            raise RuntimeError(f"target {target_id} status {t['status']}: {t.get('statusReasons')}")
        time.sleep(5)
    raise TimeoutError(f"target {target_id} not READY within {timeout}s")


def create(with_openai: bool = False) -> None:
    """Provision the single Gateway. Default: Bedrock inference target only (no API
    key needed — runnable with just Bedrock access). Pass with_openai=True to also
    add the OpenAI first-party example target (requires OPENAI_API_KEY). The Azure
    example target is provisioned the same way from target-azure-openai.json; wire
    it in by analogy when you need it.

    Safe to run again: if the recorded gateway exists it is kept, if not it is recreated.
    """
    openai_key = _require_openai_key() if with_openai else None   # before any resource exists
    gid = _existing_gateway()
    if gid:
        if with_openai and "openai_target_id" not in _manifest():
            sys.exit(f"Gateway {gid} exists without the OpenAI target. Run `teardown`, then `create --with-openai`.")
        print(f"Gateway {gid} already exists; nothing to create.")
        return

    print("1/4 IAM role ...")
    role_arn = _ensure_role(with_api_key=with_openai)

    print("2/4 gateway ...")
    g = acc.create_gateway(
        name=GATEWAY_NAME,
        roleArn=role_arn,
        authorizerType="AWS_IAM",
        protocolType="MCP",
        description="Model Upgrade module: single inference seam (Bedrock default; OpenAI/Azure optional).",
    )
    gateway_id = g["gatewayId"]
    _record(gateway_id=gateway_id)
    print(f"  created gateway {gateway_id}, waiting for READY ...")
    _wait_ready(gateway_id)

    print("3/4 Bedrock inference target (default live path) ...")
    bedrock_cfg = _load_target(BEDROCK_TARGET)
    t2 = acc.create_gateway_target(
        gatewayIdentifier=gateway_id,
        name=bedrock_cfg["name"],
        targetConfiguration=bedrock_cfg["targetConfiguration"],
        credentialProviderConfigurations=bedrock_cfg["credentialProviderConfigurations"],
    )
    _record(bedrock_target_id=t2["targetId"])
    print(f"  created target {t2['targetId']}, waiting for READY ...")
    _wait_target_ready(gateway_id, t2["targetId"])

    if with_openai:
        print("4/4 OpenAI first-party inference target (example) ...")
        cp_arn = _ensure_openai_key_provider(openai_key)
        openai_cfg = _load_target(OPENAI_TARGET)
        openai_cfg["credentialProviderConfigurations"][0]["credentialProvider"][
            "apiKeyCredentialProvider"]["providerArn"] = cp_arn
        t1 = acc.create_gateway_target(
            gatewayIdentifier=gateway_id,
            name=openai_cfg["name"],
            targetConfiguration=openai_cfg["targetConfiguration"],
            credentialProviderConfigurations=openai_cfg["credentialProviderConfigurations"],
        )
        _record(openai_target_id=t1["targetId"])
        print(f"  created target {t1['targetId']}, waiting for READY ...")
        _wait_target_ready(gateway_id, t1["targetId"])
    else:
        print("4/4 skipping OpenAI/Azure example targets (Bedrock-only). Use --with-openai to add OpenAI.")

    base_url = inference_base_url(g["gatewayUrl"])
    _save_resolved(gateway_id=gateway_id, gateway_url=g["gatewayUrl"],
                   inference_base_url=base_url, region=REGION)
    print(f"\nGateway ready. Inference base_url:\n  {base_url}")


def _ensure_openai_key_provider(api_key: str) -> str:
    """Create the API-key credential provider and return its ARN. If a provider of that name
    exists and this module recorded it (an earlier, interrupted create), refresh its key;
    if it exists and is not recorded, it is someone else's: stop. The key is never printed."""
    try:
        cp = acc.create_api_key_credential_provider(name=OPENAI_KEY_NAME, apiKey=api_key)
        _record(credential_provider_name=OPENAI_KEY_NAME)
        return cp["credentialProviderArn"]
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("ConflictException", "ValidationException"):
            raise
        try:
            found = acc.get_api_key_credential_provider(name=OPENAI_KEY_NAME)
        except ClientError:
            raise e   # not a name clash: the original error stands
    if _manifest().get("credential_provider_name") != OPENAI_KEY_NAME:
        sys.exit(f"A credential provider named {OPENAI_KEY_NAME} already exists and was not created by "
                 "this module's record. Delete it or pick another name; it was not changed.")
    acc.update_api_key_credential_provider(name=OPENAI_KEY_NAME, apiKey=api_key)
    return found["credentialProviderArn"]


def status() -> None:
    m = _manifest()
    gid = m.get("gateway_id")
    if not gid:
        sys.exit("No gateway recorded. Run `create` first.")
    g = acc.get_gateway(gatewayIdentifier=gid)
    print("gateway:", gid, g["status"])
    for key in ("openai_target_id", "bedrock_target_id"):
        tid = m.get(key)
        if tid:
            t = acc.get_gateway_target(gatewayIdentifier=gid, targetId=tid)
            print(f"  {key}: {tid} {t['status']}")


def endpoint() -> None:
    if not RESOLVED_PATH.exists():
        sys.exit("No resolved gateway yet. Run `create` first.")
    print(json.loads(RESOLVED_PATH.read_text())["inference_base_url"])


_GONE = ("ResourceNotFoundException", "NoSuchEntity")  # already deleted: counts as done


def _delete_target(gid: str, tid: str) -> bool:
    """True when the target is deleted, already gone, or on its way out (DELETING)."""
    try:
        acc.delete_gateway_target(gatewayIdentifier=gid, targetId=tid)
        print(f"deleted target {tid}")
        return True
    except ClientError as e:
        code = e.response["Error"]["Code"]
        print(f"target {tid}: {code}")
        if code in _GONE:
            return True
        try:   # a second delete of a target that is already DELETING is refused with ValidationException
            return acc.get_gateway_target(gatewayIdentifier=gid, targetId=tid).get("status") == "DELETING"
        except ClientError as e2:
            return e2.response["Error"]["Code"] in _GONE


def _delete_gateway(gid: str) -> bool:
    # Target deletion is async; the gateway refuses deletion while any target is still
    # attached. Wait for targets to drain, then retry a few times.
    for attempt in range(5):
        try:
            if not acc.list_gateway_targets(gatewayIdentifier=gid).get("items", []):
                acc.delete_gateway(gatewayIdentifier=gid)
                print(f"deleted gateway {gid}")
                return True
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in _GONE:
                print(f"gateway {gid}: already deleted")
                return True
            print(f"gateway {gid} (attempt {attempt}): {code}")
        time.sleep(8)
    print(f"gateway {gid}: could not delete (targets may still be draining)")
    return False


def _delete_role(name: str) -> bool:
    """Delete the role only if this module created it (tag check). True when it is gone or left alone on purpose."""
    try:
        role = iam.get_role(RoleName=name)["Role"]
        if not _owned(role):
            print(f"role {name}: not created by this module (no {OWNER_TAG['Key']} tag), left in place. "
                  "Remove it yourself if it is yours.")
            return True
        for p in iam.list_role_policies(RoleName=name)["PolicyNames"]:
            iam.delete_role_policy(RoleName=name, PolicyName=p)
        iam.delete_role(RoleName=name)
        print(f"deleted IAM role {name}")
        return True
    except ClientError as e:
        code = e.response["Error"]["Code"]
        print(f"role: {code}")
        return code in _GONE


def teardown() -> None:
    """Delete what `create` recorded. Each thing is dropped from the record as soon as it is
    gone (`.resolved.json` goes with the gateway), and the record file is removed once
    nothing is left. If any delete fails the rest of the record is kept, so running teardown
    again retries exactly what is left."""
    m = _manifest()
    if not m:
        RESOLVED_PATH.unlink(missing_ok=True)
        print("Nothing recorded to tear down.")
        return
    failed: list[str] = []
    gid = m.get("gateway_id")
    # targets -> gateway -> credential provider -> role (reverse of create)
    if gid:
        for key in ("openai_target_id", "bedrock_target_id"):
            if m.get(key) and not _delete_target(gid, m[key]):
                failed.append(f"target {m[key]}")
        if _delete_gateway(gid):
            RESOLVED_PATH.unlink(missing_ok=True)   # it only describes the gateway
            _forget("gateway_id", "openai_target_id", "bedrock_target_id")
        else:
            failed.append(f"gateway {gid}")
    if m.get("credential_provider_name"):
        try:
            acc.delete_api_key_credential_provider(name=m["credential_provider_name"])
            print(f"deleted credential provider {m['credential_provider_name']}")
            _forget("credential_provider_name")
        except ClientError as e:
            code = e.response["Error"]["Code"]
            print(f"credential provider: {code}")
            if code in _GONE:
                _forget("credential_provider_name")
            else:
                failed.append(f"credential provider {m['credential_provider_name']}")
    if m.get("role_name"):
        if _delete_role(m["role_name"]):
            _forget("role_name")
        else:
            failed.append(f"IAM role {m['role_name']}")
    if failed:
        sys.exit(f"teardown incomplete: {', '.join(failed)}. What is left is kept in {TEARDOWN_PATH.name}; "
                 "run teardown again to retry.")
    TEARDOWN_PATH.unlink(missing_ok=True)
    RESOLVED_PATH.unlink(missing_ok=True)
    print("teardown complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "endpoint", "status", "teardown"])
    parser.add_argument("--with-openai", action="store_true",
                        help="also add the OpenAI first-party example target (needs OPENAI_API_KEY)")
    args = parser.parse_args()
    if args.action == "create":
        create(with_openai=args.with_openai)
    else:
        {"endpoint": endpoint, "status": status, "teardown": teardown}[args.action]()


if __name__ == "__main__":
    main()
