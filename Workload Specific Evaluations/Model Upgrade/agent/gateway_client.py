"""Call models through the AgentCore Gateway, signing every request with SigV4.

The Gateway is created with `authorizerType="AWS_IAM"` (gateway/setup_gateway.py), so it
accepts only requests signed with AWS credentials, and the caller needs
`bedrock-agentcore:InvokeGateway` on that Gateway. There are no tokens or API keys.

Credentials come from boto3's default chain on every request: the AgentCore Runtime's
execution role when the agent runs on Runtime, your AWS profile on a laptop. They refresh
on their own, so long runs don't fail when temporary credentials expire.

Switching models is only a change of the `model` string (ModelSpec.gateway_model); the
agent code and this client stay the same.
"""
from __future__ import annotations

import os

import boto3
import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

SIGNING_SERVICE = "bedrock-agentcore"
GATEWAY_URL_ENV = "MODEL_UPGRADE_GATEWAY_URL"   # optional override of the Gateway URL
MAX_RETRIES = 3   # retries with backoff on 429 / 5xx, so a brief model-side outage doesn't end a conversation (each try waits up to the 120 s timeout)


class SigV4(httpx.Auth):
    """httpx auth hook: adds a SigV4 signature to each outgoing request."""

    requires_request_body = True  # the signature covers the body

    def __init__(self, region: str, session: boto3.Session | None = None):
        self.region = region
        self.session = session or boto3.Session()

    def auth_flow(self, request: httpx.Request):
        credentials = self.session.get_credentials()
        if credentials is None:
            raise RuntimeError("No AWS credentials found for signing Gateway requests.")
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("authorization", "connection")}
        aws_request = AWSRequest(method=request.method, url=str(request.url), data=request.content, headers=headers)
        SigV4Auth(credentials.get_frozen_credentials(), SIGNING_SERVICE, self.region).add_auth(aws_request)
        request.headers.update(dict(aws_request.headers.items()))
        yield request


def gateway_base_url() -> str:
    """The Gateway's /inference/v1 URL: from the environment on Runtime, else from setup."""
    url = os.environ.get(GATEWAY_URL_ENV)
    if url:
        return url
    import model_config as mc  # laptop: written by gateway/setup_gateway.py create
    return mc.gateway_inference_base_url()


def sync_client(region: str, base_url: str | None = None):
    """A plain OpenAI client (Chat Completions) for one-off calls, e.g. the optimizer.
    Use it as `with sync_client(region) as client:` so its connection pool is closed."""
    from openai import OpenAI
    return OpenAI(base_url=base_url or gateway_base_url(), api_key="unused-signed-with-sigv4",
                  max_retries=MAX_RETRIES, http_client=httpx.Client(auth=SigV4(region), timeout=120))


def gateway_model(model, region: str, base_url: str | None = None, **params):
    """A Strands model whose calls go through the Gateway, signed with SigV4.

    `model` is a ModelSpec or its `gateway_model` string (e.g. "bedrock/us.openai.gpt-6-luna").

    Uses the OpenAI Responses API (`/inference/v1/responses`): the GPT Luna models on
    Bedrock accept tool calls there, but not through Chat Completions. Strands opens a
    fresh OpenAI client per request; each one gets its own signing httpx client, so
    nothing is shared across event loops.
    """
    from strands.models.openai_responses import OpenAIResponsesModel

    url = base_url or gateway_base_url()

    class _GatewayResponsesModel(OpenAIResponsesModel):
        def _resolve_client_args(self):
            return {"base_url": url, "api_key": "unused-signed-with-sigv4", "max_retries": MAX_RETRIES,
                    "http_client": httpx.AsyncClient(auth=SigV4(region), timeout=120)}

    model_id = model if isinstance(model, str) else model.gateway_model
    return _GatewayResponsesModel(model_id=model_id, params=dict(params))
