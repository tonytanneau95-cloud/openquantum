"""Command-line interface for openquantum."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from openquantum.archive import RunArchive
from openquantum.config import ChallengeConfig, LLMConfig, RunConfig
from openquantum.lean_verifier import LeanVerifier, MockLeanVerifier, Verifier
from openquantum.llm import LLMClient, MockLLMClient, OpenAICompatibleClient
from openquantum.loop import DiscoveryLoop


def _cmd_inspect(args: argparse.Namespace) -> int:
    challenge = ChallengeConfig.from_json(Path(args.challenge))
    print(f"Challenge module : {challenge.challenge_module} ({challenge.challenge_rel_path()})")
    print(f"Solution module  : {challenge.solution_module} ({challenge.solution_rel_path()})")
    print(f"Allow disproofs  : {challenge.allow_disproofs}")
    print(f"Permitted axioms : {', '.join(challenge.permitted_axioms)}")
    print(f"Definitions ({len(challenge.definition_names)}):")
    for d in challenge.definition_names:
        print(f"  - {d}")
    print(f"Theorems ({len(challenge.theorem_names)}):")
    for t in challenge.theorem_names:
        print(f"  - {t}")
    cost_def = challenge.cost_definition_name()
    if cost_def:
        print(f"Detected cost def: {cost_def}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    challenge_path = Path(args.challenge)
    challenge = ChallengeConfig.from_json(challenge_path)

    default_fqc = os.environ.get("OPENQUANTUM_FQC_DIR", "vendor/formal-quantum-computation")
    fqc_dir = Path(args.fqc_dir or default_fqc)

    run_config = RunConfig(
        fqc_dir=fqc_dir,
        challenge_path=challenge_path,
        runs_dir=Path(args.runs_dir),
        max_iters=args.max_iters,
        use_comparator=args.use_comparator,
        build_timeout_s=args.build_timeout,
        cost_def=args.cost_def,
        dry_run=args.dry_run,
    )

    cost_def = args.cost_def or challenge.cost_definition_name() or "cost"
    cost_short = cost_def.rsplit(".", 1)[-1]

    llm_client: LLMClient
    verifier: Verifier
    if args.dry_run:
        llm_client = MockLLMClient(cost_def_short=cost_short)
        verifier = MockLeanVerifier()
    else:
        llm_cfg = LLMConfig.from_env(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
        )
        llm_client = OpenAICompatibleClient(llm_cfg)
        verifier = LeanVerifier(
            fqc_dir=fqc_dir,
            challenge_path=challenge_path,
            use_comparator=args.use_comparator,
            build_timeout_s=args.build_timeout,
        )

    loop = DiscoveryLoop(
        challenge=challenge,
        run_config=run_config,
        llm_client=llm_client,
        verifier=verifier,
    )
    summary = loop.run()

    print("\nRun complete:")
    print(f"  Run directory : {summary.run_dir}")
    print(f"  Iterations    : {summary.iterations}")
    print(f"  Verified      : {summary.verified_count}")
    print(f"  Best cost     : {summary.best_cost}")
    print(
        f"  Tokens        : {summary.total_prompt_tokens} prompt / "
        f"{summary.total_completion_tokens} completion"
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    summary = RunArchive.summarize(Path(args.run_dir))
    print(f"Run directory : {summary['run_dir']}")
    print(f"Iterations    : {summary['iterations']}")
    print(f"Verified      : {summary['verified_count']}")
    print(f"Best cost     : {summary['best_cost']}")
    print(f"Best iter     : {summary['best_iteration']}")
    print(
        f"Tokens        : {summary['total_prompt_tokens']} prompt / "
        f"{summary['total_completion_tokens']} completion"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openquantum",
        description="Evolutionary LLM + Lean 4 verification harness for formal-quantum-computation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a Comparator ChallengeJson file.")
    p_inspect.add_argument("--challenge", required=True, help="Path to ChallengeJson file.")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_run = sub.add_parser("run", help="Run the synthesis -> verify -> optimize loop.")
    p_run.add_argument("--challenge", required=True, help="Path to ChallengeJson file.")
    p_run.add_argument("--fqc-dir", default=None, help="Path to formal-quantum-computation checkout.")
    p_run.add_argument("--model", default=None, help="LLM model name.")
    p_run.add_argument("--base-url", default=None, help="OpenAI-compatible base URL.")
    p_run.add_argument("--api-key", default=None, help="API key (or set OPENAI_API_KEY).")
    p_run.add_argument("--max-iters", type=int, default=6, help="Maximum iterations (default: 6).")
    p_run.add_argument("--runs-dir", default="runs", help="Directory for run artifacts.")
    p_run.add_argument(
        "--use-comparator",
        action="store_true",
        help="Run `lake comparator --config` after `lake build`.",
    )
    p_run.add_argument(
        "--build-timeout",
        type=int,
        default=300,
        help="Timeout in seconds for lake commands (default: 300).",
    )
    p_run.add_argument("--cost-def", default=None, help="Lean cost constant name to extract.")
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Use deterministic mock LLM and mock verifier without Lean/network.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_status = sub.add_parser("status", help="Show summary metrics for a completed or active run.")
    p_status.add_argument("--run-dir", required=True, help="Path to a runs/<run_id> directory.")
    p_status.set_defaults(func=_cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
