"""Deploy and remove the alternative harness's AgentCore Runtime with direct API calls.

Why not the AgentCore CLI, like the default agent? The CLI builds a code package from `pyproject.toml`
and uploads it, but the package it uploads loses the executable bit of the harness binary: the Runtime
fails with "Permission denied" when it starts it. This module builds its own zip (build_zip.py), which
keeps the bit, and creates the Runtime from it. The default agent's deploy is untouched.

deploy(gateway_id) creates, in order, and records each one in RECORD_PATH the moment it exists:
    an S3 bucket for the code package -> an IAM role for the Runtime (it may invoke this one Gateway) ->
    the Runtime (code package + the OpenTelemetry entry point + the environment that sends spans to CloudWatch)
teardown() deletes exactly what the record lists, each step even if another fails, and can be repeated: a
second run finds nothing recorded and does nothing. Only resources this module created are ever deleted.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

import model_config as mc

HERE = Path(__file__).resolve().parent
RECORD_PATH = HERE / ".deployed.json"          # what this module created; not committed
NAME_PREFIX = "model-upgrade-alt"              # bucket and role names
RUNTIME_NAME = "TravelAgentAlt"
TAGS = {"workshop": "gen-ai-evaluations", "model-upgrade": "alt-harness"}
ENTRY_POINT = ["opentelemetry-instrument", "alt_runtime_app.py"]   # the wrapper starts the exporters; see otel_emit.py
ENVIRONMENT = {"AGENT_OBSERVABILITY_ENABLED": "true", "OTEL_PYTHON_DISTRO": "aws_distro",
               "OTEL_PYTHON_CONFIGURATOR": "aws_configurator", "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
               "OTEL_TRACES_EXPORTER": "otlp"}
READY_TIMEOUT_S = 900


# --- the record -------------------------------------------------------------------

def _record() -> dict:
    return json.loads(RECORD_PATH.read_text()) if RECORD_PATH.exists() else {}


def _save(record: dict) -> None:
    RECORD_PATH.write_text(json.dumps(record, indent=2) + "\n")


def runtime_info() -> dict:
    """{runtime_arn, runtime_id} of the deployed alternative runtime."""
    record = _record()
    if "runtime_arn" not in record:
        raise RuntimeError("The alternative harness is not deployed. Run live_run.setup(...) with harness set to it first.")
    return {"runtime_arn": record["runtime_arn"], "runtime_id": record["runtime_id"]}


def _gone(error: ClientError) -> bool:
    return error.response["Error"]["Code"] in ("ResourceNotFoundException", "NoSuchEntity", "NoSuchBucket", "404", "NotFound")


def _clients():
    return (boto3.client("bedrock-agentcore-control", region_name=mc.AWS_REGION), boto3.client("iam"),
            boto3.client("s3", region_name=mc.AWS_REGION))


# --- deploy ----------------------------------------------------------------------

def _ensure_bucket(s3, account: str, record: dict) -> str:
    name = record.get("bucket") or f"{NAME_PREFIX}-{account}-{mc.AWS_REGION}"
    try:
        s3.head_bucket(Bucket=name)
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise      # 403: the name exists in another account; nothing of ours to reuse or delete
        s3.create_bucket(Bucket=name, **({} if mc.AWS_REGION == "us-east-1" else
                                         {"CreateBucketConfiguration": {"LocationConstraint": mc.AWS_REGION}}))
        record["bucket"] = name
        _save(record)    # written down before anything else can fail
        s3.put_bucket_tagging(Bucket=name, Tagging={"TagSet": [{"Key": k, "Value": v} for k, v in TAGS.items()]})
        s3.put_public_access_block(Bucket=name, PublicAccessBlockConfiguration=dict(
            BlockPublicAcls=True, IgnorePublicAcls=True, BlockPublicPolicy=True, RestrictPublicBuckets=True))
    return name


def _role_policy(account: str, gateway_id: str, bucket: str) -> dict:
    """Least privilege: logs and telemetry for the Runtime itself, invoking this one Gateway, reading the code package."""
    region = mc.AWS_REGION
    return {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents",
                                       "logs:DescribeLogStreams", "logs:DescribeLogGroups"],
         "Resource": f"arn:aws:logs:{region}:{account}:log-group:/aws/bedrock-agentcore/*"},
        {"Effect": "Allow", "Action": ["xray:PutTraceSegments", "xray:PutTelemetryRecords", "xray:GetSamplingRules",
                                       "xray:GetSamplingTargets"], "Resource": "*"},
        {"Effect": "Allow", "Action": "cloudwatch:PutMetricData", "Resource": "*",
         "Condition": {"StringEquals": {"cloudwatch:namespace": "bedrock-agentcore"}}},
        {"Effect": "Allow", "Action": "bedrock-agentcore:InvokeGateway",
         "Resource": f"arn:aws:bedrock-agentcore:{region}:{account}:gateway/{gateway_id}"},
        {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{bucket}/*"}]}


def _ensure_role(iam, account: str, gateway_id: str, bucket: str, record: dict) -> str:
    name = record.get("role") or f"{NAME_PREFIX}-runtime-role"
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "bedrock-agentcore.amazonaws.com"}, "Action": "sts:AssumeRole",
        "Condition": {"StringEquals": {"aws:SourceAccount": account}}}]}
    try:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust), Description="Model Upgrade module: "
                              "alternative harness Runtime role", Tags=[{"Key": k, "Value": v} for k, v in TAGS.items()])["Role"]["Arn"]
        record["role"] = name
        _save(record)
        fresh = True
    except iam.exceptions.EntityAlreadyExistsException:
        role = iam.get_role(RoleName=name)["Role"]
        if {"Key": "model-upgrade", "Value": "alt-harness"} not in (role.get("Tags") or []):
            raise RuntimeError(f"IAM role {name} already exists and was not created by this module; remove or rename it.") from None
        arn, fresh = role["Arn"], False
        iam.update_assume_role_policy(RoleName=name, PolicyDocument=json.dumps(trust))
        record["role"] = name
        _save(record)
    iam.put_role_policy(RoleName=name, PolicyName="alt-runtime", PolicyDocument=json.dumps(_role_policy(account, gateway_id, bucket)))
    if fresh:
        time.sleep(10)   # let the new role propagate before the Runtime assumes it
    return arn


def _artifact(bucket: str, key: str) -> dict:
    return {"codeConfiguration": {"code": {"s3": {"bucket": bucket, "prefix": key}}, "runtime": "PYTHON_3_12",
                                   "entryPoint": ENTRY_POINT}}


def _wait_ready(control, runtime_id: str) -> dict:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        runtime = control.get_agent_runtime(agentRuntimeId=runtime_id)
        if runtime["status"] == "READY":
            return runtime
        if runtime["status"] in ("CREATE_FAILED", "UPDATE_FAILED") or time.monotonic() > deadline:
            raise RuntimeError(f"Runtime {runtime_id} is {runtime['status']}: {runtime.get('failureReason', 'timed out')}")
        time.sleep(5)


def _create_or_update_runtime(control, role_arn: str, bucket: str, key: str, record: dict) -> dict:
    common = dict(agentRuntimeArtifact=_artifact(bucket, key), roleArn=role_arn, networkConfiguration={"networkMode": "PUBLIC"},
                  protocolConfiguration={"serverProtocol": "HTTP"}, environmentVariables=ENVIRONMENT,
                  lifecycleConfiguration={"idleRuntimeSessionTimeout": 900, "maxLifetime": 3600})
    if record.get("runtime_id"):    # repeated deploy: ship the new package to the runtime this module made
        control.update_agent_runtime(agentRuntimeId=record["runtime_id"], **common)
        return _wait_ready(control, record["runtime_id"])
    for attempt in range(6):
        try:
            created = control.create_agent_runtime(agentRuntimeName=RUNTIME_NAME, tags=TAGS, **common)
            break
        except ClientError as e:        # a new role can take a few seconds to be assumable
            if e.response["Error"]["Code"] != "ValidationException" or "role" not in str(e).lower() or attempt == 5:
                raise
            time.sleep(10)
    record.update(runtime_id=created["agentRuntimeId"], runtime_arn=created["agentRuntimeArn"], runtime_name=RUNTIME_NAME)
    _save(record)
    return _wait_ready(control, created["agentRuntimeId"])


def deploy(gateway_id: str) -> dict:
    """Build the code package if it is missing or out of date, then create or update the Runtime. Returns runtime_info()."""
    import agent_alt.build_zip as build
    if build.needs_build():
        build.main()
    control, iam, s3 = _clients()
    account = boto3.client("sts").get_caller_identity()["Account"]
    record = _record()
    bucket = _ensure_bucket(s3, account, record)
    role_arn = _ensure_role(iam, account, gateway_id, bucket, record)
    digest = hashlib.sha256(build.ZIP_PATH.read_bytes()).hexdigest()[:16]
    key = f"agent_alt/{digest}.zip"
    print(f"  uploading {build.ZIP_PATH.stat().st_size / 2**20:.0f} MiB code package to s3://{bucket}/{key}", flush=True)
    s3.upload_file(str(build.ZIP_PATH), bucket, key)
    print("  creating the Runtime (several minutes) ...", flush=True)
    _create_or_update_runtime(control, role_arn, bucket, key, record)
    return runtime_info()


# --- teardown ---------------------------------------------------------------------

def _delete_runtime(control, record: dict) -> None:
    runtime_id = record["runtime_id"]
    try:
        for endpoint in control.list_agent_runtime_endpoints(agentRuntimeId=runtime_id).get("runtimeEndpoints", []):
            if endpoint["name"] != "DEFAULT":
                control.delete_agent_runtime_endpoint(agentRuntimeId=runtime_id, endpointName=endpoint["name"])
        control.delete_agent_runtime(agentRuntimeId=runtime_id)
    except ClientError as e:
        if not _gone(e):
            raise
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:       # the role and bucket may be removed only once the Runtime is gone
        try:
            control.get_agent_runtime(agentRuntimeId=runtime_id)
        except ClientError as e:
            if _gone(e):
                break
            raise
        time.sleep(5)
    else:
        raise RuntimeError(f"Runtime {runtime_id} is still being deleted")
    try:
        boto3.client("logs", region_name=mc.AWS_REGION).delete_log_group(logGroupName=f"/aws/bedrock-agentcore/runtimes/{runtime_id}-DEFAULT")
    except ClientError as e:
        if e.response["Error"]["Code"] != "ResourceNotFoundException":
            raise


def _delete_role(iam, record: dict) -> None:
    name = record["role"]
    try:
        for policy in iam.list_role_policies(RoleName=name)["PolicyNames"]:
            iam.delete_role_policy(RoleName=name, PolicyName=policy)
        iam.delete_role(RoleName=name)
    except ClientError as e:
        if not _gone(e):
            raise


def _delete_bucket(s3, record: dict) -> None:
    name = record["bucket"]
    try:
        bucket = boto3.resource("s3", region_name=mc.AWS_REGION).Bucket(name)
        bucket.objects.all().delete()
        bucket.object_versions.all().delete()
        bucket.delete()
    except ClientError as e:
        if not _gone(e):
            raise


def teardown() -> list[str]:
    """Delete what deploy() recorded. Returns what was removed; raises after trying every step if any failed."""
    record = _record()
    if not record:
        return []
    control, iam, s3 = _clients()
    done, failed = [], []
    steps = [("Runtime", ("runtime_id", "runtime_arn", "runtime_name"), lambda: _delete_runtime(control, record)),
             ("IAM role", ("role",), lambda: _delete_role(iam, record)),
             ("S3 bucket", ("bucket",), lambda: _delete_bucket(s3, record))]
    for label, keys, delete in steps:
        if keys[0] not in record:
            continue
        try:
            delete()
        except Exception as e:  # noqa: BLE001 - keep going: each resource is independent
            failed.append(f"{label} ({e})")
            continue
        for key in keys:
            record.pop(key, None)
        done.append(label)
        _save(record)
    if failed:
        raise RuntimeError("could not remove: " + "; ".join(failed))
    RECORD_PATH.unlink(missing_ok=True)
    return done
