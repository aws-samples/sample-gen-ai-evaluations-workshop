"""Shared setup for the offline tests: no AWS calls, no credentials, no network.

Run from the module folder:  python -m pytest tests
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
# boto3 clients are created at import time by the gateway script; they never send a request in these tests.
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")
os.environ.pop("OPENAI_API_KEY", None)


def client_error(code: str, op: str = "Op") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "test"}}, op)


@pytest.fixture
def error():
    return client_error


@pytest.fixture
def sg(tmp_path, monkeypatch):
    """gateway/setup_gateway.py loaded fresh, with its record files in a temp folder and no sleeping."""
    spec = importlib.util.spec_from_file_location("setup_gateway_under_test", MODULE / "gateway" / "setup_gateway.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "TEARDOWN_PATH", tmp_path / ".teardown.json")
    monkeypatch.setattr(mod, "RESOLVED_PATH", tmp_path / ".resolved.json")
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    return mod


@pytest.fixture(autouse=True)
def _no_real_alt_deploy_record(tmp_path, monkeypatch):
    """A test must never read the record of a real alternative-harness deploy (agent_alt/.deployed.json)."""
    from agent_alt import deploy
    monkeypatch.setattr(deploy, "RECORD_PATH", tmp_path / "alt-deployed.json")
