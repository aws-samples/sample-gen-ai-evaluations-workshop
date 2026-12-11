"""Central configuration for the Model Upgrade module.

Every model ID, price, region, and fan-out knob lives here so that pointing the
module at a different source/target model or scaling the run up to your own data
is a one-line change, never a notebook rewrite.

The agent never talks to these backends directly: all inference is routed through
a single AgentCore Gateway inference target (see gateway/). These IDs tell the
Gateway which backend serves each candidate and tell the cost math which price to
apply.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path as _SharedPath


AWS_REGION = "us-east-1"

# The workshop's shared model config, Foundational Evaluations/model_config.py. This
# folder's own file has the same name, so it is loaded by path rather than imported.
_SHARED_FILE = _SharedPath(__file__).resolve().parents[2] / "Foundational Evaluations" / "model_config.py"
_spec = importlib.util.spec_from_file_location("workshop_shared_model_config", _SHARED_FILE)
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)

_GEO_PREFIXES = ("us", "eu", "apac", "global", "us-gov", "ca", "jp", "au")


def _without_geo_prefix(model_id: str) -> str:
    """`us.amazon.nova-micro-v1:0` -> `amazon.nova-micro-v1:0`; other IDs are returned unchanged."""
    head, _, rest = model_id.partition(".")
    return rest if head in _GEO_PREFIXES and rest else model_id


@dataclass(frozen=True)
class ModelSpec:
    """One end of the migration. `provider` selects the Gateway inference target.

    `provider` doubles as the Gateway inference-target NAME, so the agent's
    `model` field (`{provider}/{model_id}`) routes to the matching target:
      - "bedrock"       -> the Bedrock inference target (default live path)
      - "openai"        -> the OpenAI first-party inference target (example)
      - "azure"         -> the Azure OpenAI inference target (example)
    """

    label: str
    model_id: str
    provider: str  # gateway inference-target name: "bedrock" | "openai" | "azure"
    price_in_per_1m: float  # USD per 1M input tokens
    price_out_per_1m: float  # USD per 1M output tokens

    @property
    def gateway_model(self) -> str:
        """The value the agent puts in the request `model` field.

        The Gateway routes by this string. We use the target-qualified form
        `{targetName}/{modelId}` (e.g. `openai/gpt-4.1`,
        `bedrock/anthropic.claude-sonnet-5-5`) so routing is unambiguous even when
        two targets could match the same bare ID. The agent calls ONE endpoint and
        only this string changes between source and target.
        """
        return f"{self.provider}/{self.model_id}"


# NOTE on prices: Bedrock models use on-demand prices per 1M tokens for the `us.` cross-region
# inference profiles in us-east-1, from the AWS Price List API (service AmazonBedrockFoundationModels,
# usage types *_input_tokens_standard / *_output_tokens_standard), checked 2026-11-23. Prices
# vary by region and change over time: re-check before you trust a cost figure. The OpenAI
# first-party and Azure examples are placeholders.

# --- The migration pair -----------------------------------------------------
# The source, target and optimizer models below are the subject of this module (the
# upgrade being tested), so they are set here and not in the workshop's shared model
# config. Only the judge, which is a general-purpose choice, comes from the shared file.
# DEFAULT LIVE PATH: both ends on Amazon Bedrock, so anyone with only Bedrock
# access can run the whole module end to end. We migrate an OpenAI-on-Bedrock
# model from one version to the next: GPT-5.6 Luna -> GPT-6 Luna.
#
# SOURCE: current production model.
SOURCE_MODEL = ModelSpec(
    label="GPT-5.6 Luna (Amazon Bedrock)",
    model_id="us.openai.gpt-5.6-luna",
    provider="bedrock",
    price_in_per_1m=0.22,
    price_out_per_1m=1.32,
)

# TARGET: upgrade candidate (the newer version).
TARGET_MODEL = ModelSpec(
    label="GPT-6 Luna (Amazon Bedrock)",
    model_id="us.openai.gpt-6-luna",
    provider="bedrock",
    price_in_per_1m=0.11,
    price_out_per_1m=0.55,
)

# --- Example: migrate FROM (or TO) a non-Bedrock model ----------------------
# Many customers run their current model on OpenAI first-party or Azure OpenAI and
# want to migrate to (or from) Bedrock. The Gateway's single inference seam makes
# that a config change, not an agent-code change: add the matching inference target
# (gateway/target-openai.json or gateway/target-azure-openai.json) and point one
# end of the migration at it. These are examples — the live test uses the Bedrock
# pair above. To use one, set SOURCE_MODEL (or TARGET_MODEL) to it and provision the
# corresponding gateway target with its API key credential provider.
EXAMPLE_SOURCE_OPENAI_1P = ModelSpec(
    label="GPT-4.1 (OpenAI first-party)",
    model_id="gpt-4.1",
    provider="openai",       # -> gateway/target-openai.json (endpoint https://api.openai.com)
    price_in_per_1m=2.00,    # PLACEHOLDER: check the current OpenAI price before you trust a cost figure
    price_out_per_1m=8.00,   # PLACEHOLDER
)
EXAMPLE_SOURCE_AZURE_OPENAI = ModelSpec(
    label="GPT-4.1 (Azure OpenAI)",
    model_id="gpt-4.1",      # your Azure *deployment name*; see target-azure-openai.json
    provider="azure",        # -> gateway/target-azure-openai.json (your Azure endpoint)
    price_in_per_1m=2.00,    # PLACEHOLDER — verify against your Azure OpenAI pricing
    price_out_per_1m=8.00,   # PLACEHOLDER
)

# Judge model: scores every conversation (goal success + the binary rubrics). Held FIXED
# across source and target so the score compares the two agent models, not two judges.
# It is the workshop's shared judge (JUDGE_MODEL_ID in Foundational Evaluations/
# model_config.py), the same one the other modules use. A live test with the small Nova
# Micro judge marked correct conversations as failures (e.g. "dates invalid" for valid
# YYYY-MM-DD dates), so the module uses the stronger shared judge.
JUDGE_MODEL = ModelSpec(
    label=f"{_shared.MODEL_NAMES.get(_shared.JUDGE_MODEL_ID, _shared.JUDGE_MODEL_ID)} (judge)",
    model_id=_shared.JUDGE_MODEL_ID,
    provider="bedrock",
    price_in_per_1m=2.20,
    price_out_per_1m=11.00,
)

# Judge for an AgentCore LLM-as-a-judge EVALUATOR (scripts/e2e_smoke_test.py only).
# An AgentCore evaluator built on Claude Sonnet 5 fails to create (the model rejects the
# default `temperature` parameter; see the README, "Pick the judge model carefully"), so
# that path uses the shared small model, passed without its geo prefix
# (`amazon.nova-micro-v1:0`), the form the live smoke test verified.
AGENTCORE_EVALUATOR_JUDGE_MODEL = ModelSpec(
    label=f"{_shared.MODEL_NAMES.get(_shared.CHATBOT_MODEL_ID, _shared.CHATBOT_MODEL_ID)} (AgentCore evaluator judge)",
    model_id=_without_geo_prefix(_shared.CHATBOT_MODEL_ID),
    provider="bedrock",
    price_in_per_1m=0.035,
    price_out_per_1m=0.14,
)

# Model that PLAYS THE USER in live multi-turn conversations, driven by each scenario's
# `user_goal`. Held FIXED across source and target, like the judge. It is the shared
# HAIKU_MODEL_ID (Claude Haiku 4.5): in a live test the smaller CHATBOT_MODEL_ID (Nova Micro)
# failed the simulator's structured-output step and sent that error text as the user's reply.
SIMULATOR_MODEL = ModelSpec(
    label=f"{_shared.MODEL_NAMES.get(_shared.HAIKU_MODEL_ID, _shared.HAIKU_MODEL_ID)} (simulated user)",
    model_id=_shared.HAIKU_MODEL_ID,
    provider="bedrock",
    price_in_per_1m=1.10,
    price_out_per_1m=5.50,
)

# Model that PROPOSES candidate prompts during hill climbing (the "optimizer").
# Reads the judge's reasoning on the current best prompt's failures and mutates
# toward them. Uses the target model so candidates are written by the model they
# will run on.
OPTIMIZER_MODEL = ModelSpec(
    label="GPT-6 Luna (prompt optimizer)",
    model_id="us.openai.gpt-6-luna",
    provider="bedrock",
    price_in_per_1m=0.11,
    price_out_per_1m=0.55,
)


# --- Fan-out and hill-climbing knobs ----------------------------------------
# These are the SMALL RUNNABLE DEFAULTS. Turn them up to run on your own data at
# production fan-out — this is the intended way to use the module in anger.
HARNESSES = ("strands", "codex")


@dataclass(frozen=True)
class RunConfig:
    candidates_per_generation: int = 3      # K prompts proposed each round
    max_generations: int = 4                # hill-climbing rounds before the hard stop
    # A round is "flat" when its best validation accuracy improves on the best so far by
    # less than this. The climb stops after `patience` flat rounds in a row.
    min_accuracy_gain_to_continue: float = 0.02
    # How many generations IN A ROW may fall short of that gain before the climb stops.
    # 1 = stop at the first flat generation. Raise it to give the optimizer another try:
    # with only 10 development scenarios, one flat round can be chance.
    patience: int = 1
    # How many judge reasons from the incumbent's DEVELOPMENT failures the optimizer sees
    # each round (weakest criteria first). Fewer reasons focus each round on fewer failures,
    # but the optimizer can still fix related failures it wasn't shown, so a round may gain
    # more than one scenario.
    max_feedback_reasons: int = 1
    # Use the committed full run instead of invoking anything live.
    use_committed_run: bool = True
    # Live runs only. Which scenarios of each set to run (indexes into the set's file);
    # None = all of them. A test run uses a small subset to check the wiring cheaply.
    scenario_subset: tuple[int, ...] | None = None
    max_turns: int = 6                      # simulated-user turns per conversation
    max_concurrent_sessions: int = 20       # conversations in flight at once, across every prompt and set being scored
    # Where a live run writes its results. Offline mode reads data/committed_run/ (the saved
    # full run); live runs write to data/live_run/ (a test run to data/test_run/), so a live
    # run never replaces the committed results. To publish a new run, copy it in by hand.
    results_dir: str = "data/live_run"
    # Which agent harness runs the travel agent: "strands" (the default) or "codex", the optional alternative
    # in agent_alt/ (see agent_alt/README.md). Changing it deploys one extra runtime. Compare models only
    # within one harness.
    harness: str = "strands"

    def __post_init__(self):
        if self.harness not in HARNESSES:
            raise ValueError(f"RunConfig.harness must be one of {', '.join(HARNESSES)}, not {self.harness!r}.")



RUN = RunConfig()


# Example of a turned-up configuration (what you'd run on real data):
PRODUCTION_RUN_EXAMPLE = RunConfig(
    candidates_per_generation=5,
    max_generations=8,
    min_accuracy_gain_to_continue=0.01,
    use_committed_run=False,
)


# A small live run to check every step works before a full run: 5 scenarios per set
# (indexes 0, 1, 2, 6, 7; in the development set: off-topic, memory, compound request,
# full booking and grounding), 1 generation of 2 candidates. Writes to data/test_run/, not the committed run.
TEST_RUN = RunConfig(
    candidates_per_generation=2,
    max_generations=1,
    use_committed_run=False,
    scenario_subset=(0, 1, 2, 6, 7),
    results_dir="data/test_run",
)

# --- The single Gateway seam ------------------------------------------------
import json as _json
from pathlib import Path as _Path


def gateway_inference_base_url() -> str:
    """Read the resolved Gateway `/inference/v1` base_url written by setup_gateway.py.

    The agent builds ONE OpenAI-compatible client against this base_url and selects
    the backend purely by the request `model` field (ModelSpec.gateway_model). If the
    gateway is not provisioned yet, this raises with a clear instruction.
    """
    resolved = _Path(__file__).resolve().parent / "gateway" / ".resolved.json"
    if not resolved.exists():
        raise RuntimeError(
            "Gateway not provisioned. Run `python gateway/setup_gateway.py create` "
            "first (or set use_committed_run=True to read the committed run offline)."
        )
    return _json.loads(resolved.read_text())["inference_base_url"]

