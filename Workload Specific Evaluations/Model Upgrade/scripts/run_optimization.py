"""End-to-end driver for a live run, writing real results for the notebook.

Runs the same steps as the notebook, in the same order, through the same functions
(live_run.py), headless. The results go to `results_dir` of the run config:
data/live_run/ for a full run, data/test_run/ for a test run. Neither replaces the
committed results in data/committed_run/ (what the notebook reads with
use_committed_run = True); to publish a run, copy its files there by hand.

    python scripts/run_optimization.py all          # full run (model_config.RUN, the module's default knobs)
    python scripts/run_optimization.py all --test   # small check of every step (model_config.TEST_RUN)
    python scripts/run_optimization.py climb --test # stop after choosing on validation (no holdout)
    python scripts/run_optimization.py holdout      # ONLY the holdout step, on the locked prompt saved in
                                                    # data/committed_run/holdout.json (no baseline, no climb)
    python scripts/run_optimization.py holdout --smoke   # 2 scenarios x the locked prompt only, results in data/live_run/holdout_smoke
    python scripts/run_optimization.py all --keep   # leave the Gateway and Runtime up afterwards
    python scripts/run_optimization.py all --allow-holdout-rerun   # run the holdout again (recorded; see below)
    python scripts/run_optimization.py all --config production --results-dir data/live_run
                                                    # turned-up fan-out (model_config.PRODUCTION_RUN_EXAMPLE)

Order and guards (same as the notebook):
  1. setup      Gateway + agent on AgentCore Runtime
  2. baseline   current prompt on the source and target models
  3. climb      feedback from development; each round's best = highest validation
                accuracy, then lowest cost
  4. trade-offs selection.choose() shows each candidate's trade-offs against today
  5. lock       keep the climb's final best as the final prompt
  6. holdout    the locked prompt and both current setups, once. A lock file with the prompt's
                hash and the hash of gold_holdout.jsonl is written to results_dir before the run; a second
                holdout run on the same file in the same results_dir is refused unless
                --allow-holdout-rerun is given (and then recorded); a lock for another holdout file
                does not block and is kept under `replaces`
  7. save       results written to results_dir (scores, prompts, failure reasons; the optimizer's feedback log)
                and <set>-conversations.json for each set (transcripts, tool calls, judge reasons)
  8. teardown   always, even if a step fails (unless --keep)

Needs AWS credentials with Bedrock model access, the agentcore CLI and a CDK-bootstrapped
account. It creates billable resources (an AgentCore Gateway and Runtime) and removes them
at the end unless --keep is given.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import live_run  # noqa: E402
import model_config as mc  # noqa: E402
from agent.travel_agent import SEED_PROMPT  # noqa: E402
from selection import choose  # noqa: E402

MIN_QUALITY = 0.7


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["all", "baseline", "climb", "holdout"])
    parser.add_argument("--test", action="store_true", help="small run (model_config.TEST_RUN)")
    parser.add_argument("--config", choices=["test", "default", "production"], default=None,
                        help="test = TEST_RUN, default = RUN (live), production = PRODUCTION_RUN_EXAMPLE")
    parser.add_argument("--results-dir", default=None, help="override where results are written")
    parser.add_argument("--allow-holdout-rerun", action="store_true",
                        help="run the holdout again although one already ran here (the rerun is recorded)")
    parser.add_argument("--smoke", action="store_true", help="with `holdout`: 2 scenarios, locked prompt only")
    parser.add_argument("--keep", action="store_true", help="don't tear down the AWS resources at the end")
    parser.add_argument("--harness", choices=mc.HARNESSES, default=None,
                        help="agent harness: strands (default) or the optional alternative in agent_alt/")
    args = parser.parse_args()
    name = args.config or ("test" if args.test else "default")
    cfg = {"test": mc.TEST_RUN, "default": dataclasses.replace(mc.RUN, use_committed_run=False),
           "production": mc.PRODUCTION_RUN_EXAMPLE}[name]
    if args.results_dir:
        cfg = dataclasses.replace(cfg, results_dir=args.results_dir)
    if args.harness:
        cfg = dataclasses.replace(cfg, harness=args.harness)
    if args.action == "holdout":
        cfg = dataclasses.replace(cfg, use_committed_run=False, results_dir=args.results_dir or (
            "data/live_run/holdout_smoke" if args.smoke else "data/live_run/holdout"))
        if args.smoke:
            cfg = dataclasses.replace(cfg, scenario_subset=(0, 1))
    print(f"Config: {name} | {cfg}")

    try:
        # Inside the try, so a deploy that fails partway still gets torn down.
        live_run.setup(cfg)
        if args.action == "holdout":
            from committed_run_loader import load_committed_holdout
            locked = load_committed_holdout()   # the prompt locked by the committed run; nothing is re-optimized
            holdout = live_run.run_holdout(cfg, locked["prompt"], locked["label"], allow_rerun=args.allow_holdout_rerun,
                                           configs=("target_locked",) if args.smoke else live_run.HOLDOUT_CONFIGS)
            print({k: v.accuracy for k, v in holdout.items() if k not in ("prompt", "label", "lock")})
            print("Saved:", live_run.save_holdout(cfg, holdout), live_run.dump_conversations(cfg))
            return
        baseline = live_run.run_baseline(cfg)
        if args.action == "baseline":
            return
        result = live_run.run_climb(cfg, seed_prompt=SEED_PROMPT)
        print("Climb stopped:", result.stopped_reason)
        validation = live_run.run_validation(cfg, result)
        choice = choose(validation, current=baseline["source"]["validation"], min_quality=MIN_QUALITY)
        print("Trade-offs against today:", choice.summary)
        print("Picked (highest accuracy on the validation set, then lowest cost):", result.best.label)
        holdout = None
        if args.action == "all":
            holdout = live_run.run_holdout(cfg, result.best.prompt, result.best.label, allow_rerun=args.allow_holdout_rerun)
            print({k: v.accuracy for k, v in holdout.items() if k not in ('prompt', 'label', 'lock')})
        live_run.save_run(cfg, baseline, result, validation, holdout, choice)
        for split in ("development", "validation", "holdout"):   # transcripts and judge reasons, for reading afterwards
            live_run.dump_conversations(cfg, split)
    finally:
        if not args.keep:
            live_run.teardown(cfg)


if __name__ == "__main__":
    main()
