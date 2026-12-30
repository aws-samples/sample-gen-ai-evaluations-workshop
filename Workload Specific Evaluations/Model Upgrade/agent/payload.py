"""Checks on a Runtime request before the agent acts on it.

The caller (live_run.py) is trusted to send well-formed turns, but the Runtime endpoint is a trust
boundary: a malformed request must produce an error object, not a stack trace, and the Gateway URL in
a request must not be able to point the SigV4-signed model calls at a host we did not create.
"""
from __future__ import annotations

import re

REQUIRED = {"start": ("model", "editable_prompt", "message"), "turn": ("message",)}


def gateway_url_pattern(region: str) -> re.Pattern:
    """https://<id>.gateway.bedrock-agentcore.<region>.amazonaws.com[/inference/v1]"""
    return re.compile(r"^https://[a-z0-9][a-z0-9-]*\.gateway\.bedrock-agentcore\." + re.escape(region)
                      + r"\.amazonaws\.com(/inference/v1)?/?$")


def validate(payload, region: str) -> str | None:
    """None when the request is acceptable, else a short error message for the caller."""
    if not isinstance(payload, dict):
        return "The request must be a JSON object."
    action = payload.get("action")
    if action not in REQUIRED:
        return "'action' must be 'start' or 'turn'."
    missing = [k for k in REQUIRED[action] if not isinstance(payload.get(k), str) or not payload[k].strip()]
    if missing:
        return f"Missing or empty required field(s) for '{action}': {', '.join(missing)}."
    url = payload.get("gateway_url")
    if url is not None and not (isinstance(url, str) and gateway_url_pattern(region).match(url)):
        return ("'gateway_url' must look like https://<id>.gateway.bedrock-agentcore."
                f"{region}.amazonaws.com/inference/v1")
    return None
