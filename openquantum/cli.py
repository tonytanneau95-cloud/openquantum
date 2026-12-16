"""Command-line interface for openquantum."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from openquantum.agents import AgentTeam
from openquantum.archive import RunArchive
from openquantum.bench_verifier import BenchmarkVerifier
from openquantum.clifford_sim import verify_clifford_k2_invariants
from openquantum.config import ChallengeConfig, LLMConfig, RunConfig, load_dotenv
from openquantum.dashboard import serve_dashboard
from openquantum.dataset import export_rlvr_dataset
from openquantum.dequant_oracle import (
    emit_cuda_dequant3_inline,
    emit_rust_dequant3_inline,
    verify_dequant3_invariants,
)
from openquantum.gpu_telemetry import mine_gpu_telemetry
from openquantum.hadamard_quant import (
    emit_rust_fwht8_inline,
    verify_hadamard_quant_invariants,
)
from openquantum.kv_cache_opt import (
    KVModelSpec,
    emit_rust_kv_hadamard_dot8_inline,
    optimize_kv_policy_harness2,
    plan_q8_252k_harness2,
    verify_kv_hadamard_invariants,
)
from openquantum.harness2 import (
    Harness2Engine,
    HarnessConfig,
    MockGpuProposerLLM,
    evolve_gpu_harness,
)
from openquantum.inference_loop import InferenceDiscoveryLoop, MockInferenceLLMClient
from openquantum.lean_verifier import LeanVerifier, MockLeanVerifier, Verifier
from openquantum.leaderboard import update_leaderboard_from_runs
from openquantum.llm import LLMClient, MockLLMClient, OpenAICompatibleClient
from openquantum.loop import DiscoveryLoop
from openquantum.moe_sim import HardwareProfile, Qwen4MoEModelSpec
from openquantum.qasm_export import export_lean_to_qasm
from openquantum.verify_assist import (
    MockQualityLLMClient,
    QualityHarnessLoop,
    export_quality_rlvr,
)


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
    agent_team: AgentTeam | None = None

    if args.dry_run:
        llm_client = MockLLMClient(cost_def_short=cost_short)
        verifier = MockLeanVerifier()
        if args.multi_agent:
            agent_team = AgentTeam.from_single_client(llm_client)
    else:
        prover_cfg = LLMConfig.from_env(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
        )
        llm_client = OpenAICompatibleClient(prover_cfg)
        verifier = LeanVerifier(
            fqc_dir=fqc_dir,
            challenge_path=challenge_path,
            use_comparator=args.use_comparator,
            build_timeout_s=args.build_timeout,
        )
        if args.multi_agent:
            arch_client = (
                OpenAICompatibleClient(
                    LLMConfig.from_env(
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.architect_model,
                    )
                )
                if args.architect_model
                else llm_client
            )
            critic_client = (
                OpenAICompatibleClient(
                    LLMConfig.from_env(
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.critic_model,
                    )
                )
                if args.critic_model
                else llm_client
            )
            agent_team = AgentTeam(
                prover=llm_client,
                architect=arch_client,
                critic=critic_client,
            )

    wiki_path = Path(args.wiki_path) if args.wiki_path else None
    harness_cfg = (
        HarnessConfig.load(Path(args.harness))
        if getattr(args, "harness", None)
        else None
    )
    loop = DiscoveryLoop(
        challenge=challenge,
        run_config=run_config,
        llm_client=llm_client,
        verifier=verifier,
        agent_team=agent_team,
        wiki_path=wiki_path,
        enable_multi_agent=args.multi_agent,
        harness_config=harness_cfg,
    )
    summary = loop.run()

    print("\nRun complete:")
    print(f"  Run directory : {summary.run_dir}")
    print(f"  Iterations    : {summary.iterations}")
    print(f"  Verified      : {summary.verified_count}")
    print(f"  Best cost     : {summary.best_cost}")
    print(f"  Wiki lemmas   : {len(loop.wiki.lemmas)}")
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


def install_challenges(challenges_dir: Path, fqc_dir: Path) -> tuple[int, int]:
    """Copy `.lean` specs and `.json` challenge configs into a `formal-quantum-computation` checkout."""
    src_root = Path(challenges_dir)
    dst_root = Path(fqc_dir)
    lean_dst_dir = dst_root / "QuantumComputationSpecs" / "Primitives"
    json_dst_dir = dst_root / "QuantumComputationSpecs" / "ChallengeJsons" / "Primitives"
    lean_dst_dir.mkdir(parents=True, exist_ok=True)
    json_dst_dir.mkdir(parents=True, exist_ok=True)

    lean_count = 0
    json_count = 0
    for lean_file in sorted(src_root.rglob("*.lean")):
        shutil.copy2(lean_file, lean_dst_dir / lean_file.name)
        lean_count += 1
    for json_file in sorted(src_root.rglob("*.json")):
        shutil.copy2(json_file, json_dst_dir / json_file.name)
        json_count += 1
    return lean_count, json_count


def _cmd_install_challenges(args: argparse.Namespace) -> int:
    lean_count, json_count = install_challenges(
        Path(args.challenges_dir),
        Path(args.fqc_dir),
    )
    print(
        f"Installed {lean_count} Lean specs and {json_count} ChallengeJson files into {args.fqc_dir}"
    )
    return 0


def _cmd_export_dataset(args: argparse.Namespace) -> int:
    stats = export_rlvr_dataset(
        Path(args.runs_dir),
        Path(args.out),
        verified_only=args.verified_only,
    )
    print(
        f"Exported {stats['records_written']} RLVR records "
        f"({stats['verified_records']} verified) from {stats['runs_scanned']} runs -> {args.out}"
    )
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    rows = update_leaderboard_from_runs(
        Path(args.runs_dir),
        Path(args.results),
        Path(args.out),
    )
    print(f"Updated leaderboard with {len(rows)} entries -> {args.out}")
    return 0


def _cmd_export_qasm(args: argparse.Namespace) -> int:
    lean_path = Path(args.lean)
    lean_code = lean_path.read_text(encoding="utf-8")
    report = export_lean_to_qasm(
        lean_code,
        num_qubits=args.qubits,
        source_name=lean_path.name,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.qasm_source, encoding="utf-8")
        print(
            f"Exported OpenQASM 3.0 ({report.num_qubits} qubits, "
            f"T={report.t_count}, Clifford={report.clifford_count}, "
            f"Measure={report.measure_count}) -> {out_path}"
        )
    else:
        print(report.qasm_source, end="")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    leaderboard_path = Path(args.leaderboard) if args.leaderboard else None
    serve_dashboard(
        Path(args.runs_dir),
        host=args.host,
        port=args.port,
        leaderboard_json=leaderboard_path,
        open_browser=args.open,
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    challenge_path = Path("challenges/crypto/MiniSBox4ConstCost.json")
    challenge = ChallengeConfig.from_json(challenge_path)
    runs_dir = Path(args.runs_dir)
    run_cfg = RunConfig(
        fqc_dir=Path("vendor/formal-quantum-computation"),
        challenge_path=challenge_path,
        runs_dir=runs_dir,
        max_iters=args.iters,
        dry_run=True,
    )
    client = MockLLMClient(cost_def_short="sbox4ConstCost")
    summary = DiscoveryLoop(
        challenge=challenge,
        run_config=run_cfg,
        llm_client=client,
        verifier=MockLeanVerifier(),
        agent_team=AgentTeam.from_single_client(client),
        enable_multi_agent=True,
    ).run()
    out_jsonl = runs_dir / "rlvr.jsonl"
    export_rlvr_dataset(runs_dir, out_jsonl)
    print("\nDemo complete!")
    print(f"  Best cost    : {summary.best_cost}")
    print(f"  RLVR dataset : {out_jsonl}")
    print("  Next         : run `openquantum ui` to open the live dashboard.")
    return 0


_GO_TARGETS: dict[str, tuple[str, Path]] = {
    "toffoli": (
        "QuantumComputationSpecs/ChallengeJsons/Primitives/Toffoli4TConstCost.json",
        Path("challenges/warmup/Toffoli4TConstCost.json"),
    ),
    "sbox4": (
        "QuantumComputationSpecs/ChallengeJsons/Primitives/MiniSBox4ConstCost.json",
        Path("challenges/crypto/MiniSBox4ConstCost.json"),
    ),
    "relu8": (
        "QuantumComputationSpecs/ChallengeJsons/Primitives/FixedPointReLU8ConstCost.json",
        Path("challenges/quantum_ai/FixedPointReLU8ConstCost.json"),
    ),
    "grover": (
        "QuantumComputationSpecs/ChallengeJsons/Algorithms/GroverFindAnyRelCost.json",
        Path("examples/arcsin_k25.json"),
    ),
    "arcsin": (
        "QuantumComputationSpecs/ChallengeJsons/Primitives/ArcsinK25ConstCost.json",
        Path("examples/arcsin_k25.json"),
    ),
}


def _cmd_go(args: argparse.Namespace) -> int:
    load_dotenv()
    llm_cfg = LLMConfig.from_env(api_key=args.api_key)
    if not llm_cfg.api_key:
        print(
            "Missing API key. Create `.env` from `.env.example` and set:\n"
            "  OPENAI_BASE_URL=...\n"
            "  OPENAI_API_KEY=...\n"
            "  OPENQUANTUM_MODEL=...\n"
            "Or run `openquantum demo` to test offline without an API key."
        )
        return 1

    fqc_dir = Path(os.environ.get("OPENQUANTUM_FQC_DIR", "vendor/formal-quantum-computation"))
    if fqc_dir.exists() and Path("challenges").is_dir():
        install_challenges(Path("challenges"), fqc_dir)

    rel_in_fqc, fallback_path = _GO_TARGETS[args.target]
    candidate_path = fqc_dir / rel_in_fqc
    challenge_path = candidate_path if candidate_path.exists() else fallback_path

    active_harness = Path("harness/active_harness.json")
    run_args = argparse.Namespace(
        challenge=str(challenge_path),
        fqc_dir=str(fqc_dir),
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        max_iters=args.iters,
        runs_dir=args.runs_dir,
        use_comparator=args.comparator,
        build_timeout=300,
        cost_def=None,
        multi_agent=True,
        architect_model=None,
        critic_model=None,
        wiki_path=None,
        harness=str(active_harness) if active_harness.exists() else None,
        dry_run=False,
    )
    return _cmd_run(run_args)


def _cmd_ui(args: argparse.Namespace) -> int:
    serve_dashboard(
        Path(args.runs_dir),
        host="0.0.0.0",
        port=args.port,
        leaderboard_json=Path("leaderboard/results.json"),
        open_browser=False,
    )
    return 0


def _cmd_evolve_harness(args: argparse.Namespace) -> int:
    challenge_path = Path(args.challenge)
    challenge = ChallengeConfig.from_json(challenge_path)
    default_fqc = os.environ.get("OPENQUANTUM_FQC_DIR", "vendor/formal-quantum-computation")
    fqc_dir = Path(args.fqc_dir or default_fqc)
    cost_def = challenge.cost_definition_name() or "cost"
    cost_short = cost_def.rsplit(".", 1)[-1]

    if args.dry_run:
        proposer_llm: LLMClient = MockLLMClient(cost_def_short=cost_short)

        def probe_factory() -> LLMClient:
            return MockLLMClient(cost_def_short=cost_short)

        verifier: Verifier = MockLeanVerifier()
    else:
        llm_cfg = LLMConfig.from_env(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
        )
        proposer_llm = OpenAICompatibleClient(llm_cfg)

        def probe_factory() -> LLMClient:
            return OpenAICompatibleClient(llm_cfg)

        verifier = LeanVerifier(
            fqc_dir=fqc_dir,
            challenge_path=challenge_path,
            use_comparator=args.use_comparator,
        )

    engine = Harness2Engine(
        challenge=challenge,
        challenge_path=challenge_path,
        fqc_dir=fqc_dir,
        harness_dir=Path(args.harness_dir),
        runs_dir=Path(args.runs_dir),
        proposer_llm=proposer_llm,
        probe_llm_factory=probe_factory,
        verifier=verifier,
        use_comparator=args.use_comparator,
        probe_iters=args.probe_iters,
        dry_run=args.dry_run,
    )
    entries = engine.evolve(generations=args.generations)
    adopted = sum(1 for e in entries if e.adopted)
    print(
        f"\nHarness² summary: {adopted}/{len(entries)} mutations adopted "
        f"-> {engine.active_path}"
    )
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    load_dotenv()
    llm_cfg = LLMConfig.from_env(api_key=args.api_key)
    dry_run = bool(args.dry_run)
    if not dry_run and not llm_cfg.api_key:
        print("No API key found in .env; running Harness² in offline --dry-run mode.")
        dry_run = True

    fqc_dir = Path(os.environ.get("OPENQUANTUM_FQC_DIR", "vendor/formal-quantum-computation"))
    if not dry_run and fqc_dir.exists() and Path("challenges").is_dir():
        install_challenges(Path("challenges"), fqc_dir)

    rel_in_fqc, fallback_path = _GO_TARGETS[args.target]
    candidate_path = fqc_dir / rel_in_fqc
    challenge_path = candidate_path if (not dry_run and candidate_path.exists()) else fallback_path

    evolve_args = argparse.Namespace(
        challenge=str(challenge_path),
        fqc_dir=str(fqc_dir),
        runs_dir=args.runs_dir,
        harness_dir=args.harness_dir,
        generations=args.generations,
        probe_iters=args.probe_iters,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        use_comparator=args.comparator,
        dry_run=dry_run,
    )
    return _cmd_evolve_harness(evolve_args)


def _resolve_hardware(name: str) -> HardwareProfile:
    return HardwareProfile.from_preset(name)


def _cmd_bench_laptop(args: argparse.Namespace) -> int:
    profile = _resolve_hardware(args.hardware)
    spec = Qwen4MoEModelSpec()
    print(
        f"Hardware profile: {profile.name} "
        f"(VRAM <= {profile.vram_budget_gb} GB, RAM <= {profile.ram_budget_gb} GB, NVMe {profile.nvme_bw_gbps} GB/s)"
    )
    print(
        f"Target model    : {spec.name} "
        f"({spec.num_layers}L x {spec.experts_per_layer} experts, top-{spec.top_k})"
    )

    alloc_path = Path("challenges/inference/lamq_allocator_baseline.py")
    alloc_m, _ = BenchmarkVerifier(target="allocator", profile=profile, model_spec=spec).verify(
        alloc_path.read_text(encoding="utf-8")
    )
    print(
        f"\n[lookatmyquant baseline] score={alloc_m.score} tok/s={alloc_m.tok_s} "
        f"VRAM={alloc_m.vram_gb}GB RAM={alloc_m.ram_gb}GB SSD={alloc_m.ssd_gb}GB KL={alloc_m.kl_nats}"
    )

    pref_path = Path("challenges/inference/magnitude_prefetch_baseline.py")
    pref_m, _ = BenchmarkVerifier(target="prefetch", profile=profile, model_spec=spec).verify(
        pref_path.read_text(encoding="utf-8")
    )
    print(
        f"[magnitude baseline]     score={pref_m.score} tok/s={pref_m.tok_s} "
        f"VRAM={pref_m.vram_gb}GB RAM={pref_m.ram_gb}GB vram_hit={pref_m.vram_hit_rate} "
        f"prefetch_hit={pref_m.prefetch_hit_rate} ssd_miss={pref_m.ssd_miss_rate}"
    )
    return 0


def _cmd_optimize_llm(args: argparse.Namespace) -> int:
    load_dotenv()
    llm_cfg = LLMConfig.from_env(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )
    dry_run = bool(args.dry_run)
    if not dry_run and not llm_cfg.api_key:
        print("No API key found in .env; running inference optimizer in offline --dry-run mode.")
        dry_run = True

    llm_client: LLMClient = (
        MockInferenceLLMClient(target=args.target)
        if dry_run
        else OpenAICompatibleClient(llm_cfg)
    )
    baseline_map = {
        "allocator": Path("challenges/inference/lamq_allocator_baseline.py"),
        "prefetch": Path("challenges/inference/magnitude_prefetch_baseline.py"),
    }
    profile = _resolve_hardware(args.hardware)
    trace_path = Path(args.trace) if args.trace else None

    summary = InferenceDiscoveryLoop(
        target=args.target,
        baseline_path=baseline_map[args.target],
        runs_dir=Path(args.runs_dir),
        llm_client=llm_client,
        profile=profile,
        trace_path=trace_path,
        max_iters=args.iters,
    ).run()

    print("\nInference optimization complete:")
    print(f"  Run directory : {summary.run_dir}")
    print(f"  Baseline      : score={summary.baseline_score} tok/s={summary.baseline_tok_s}")
    print(f"  Best verified : score={summary.best_score} tok/s={summary.best_tok_s}")
    print(f"  Verified      : {summary.verified_count}/{summary.iterations}")
    return 0


def _cmd_mine_gpu(args: argparse.Namespace) -> int:
    logs_dir = Path(args.logs_dir) if args.logs_dir else None
    report = mine_gpu_telemetry(
        benchmarks_dir=Path(args.benchmarks_dir),
        logs_dir=logs_dir,
        vram_budget_gb=float(args.vram_budget_gb),
    )
    print(report.render_markdown())

    if not args.evolve:
        return 0

    load_dotenv()
    llm_cfg = LLMConfig.from_env(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )
    dry_run = bool(args.dry_run)
    if not dry_run and not llm_cfg.api_key:
        print("No API key found in .env; evolving GPU harness in offline --dry-run mode.")
        dry_run = True

    proposer: LLMClient = (
        MockGpuProposerLLM() if dry_run else OpenAICompatibleClient(llm_cfg)
    )
    cfg, entry = evolve_gpu_harness(
        report=report,
        harness_dir=Path(args.harness_dir),
        proposer_llm=proposer,
        target=args.target,
        hardware=args.hardware,
        probe_iters=args.probe_iters,
        dry_run=dry_run,
    )
    verdict = "ADOPTED" if entry.adopted else "REJECTED"
    print(
        f"GPU Harness² [{verdict} v{cfg.version}] "
        f"score={entry.baseline_score}->{entry.probe_score} ({entry.mutation_summary})"
    )
    print(f"  Active config : {Path(args.harness_dir) / 'gpu_active_harness.json'}")
    print(f"  Experience log: {Path(args.harness_dir) / 'gpu_experience_library.json'}")
    return 0


def _cmd_verify_dequant(args: argparse.Namespace) -> int:
    report = verify_dequant3_invariants()
    print(
        f"Dequant3BitSpec: ok={report.ok} sorry={report.lean_has_sorry} "
        f"words={report.words_checked} lanes={report.lanes_checked} "
        f"scaled_cases={report.scaled_cases_checked} dot8_cases={report.dot8_boundary_cases_checked} "
        f"max_abs_scaled={report.max_abs_scaled} (<=32767) max_abs_dot8={report.max_abs_dot8} (<=2147483647)"
    )
    if report.errors:
        for err in report.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1
    if args.emit_cuda:
        print("\n" + emit_cuda_dequant3_inline())
    if args.emit_rust:
        print("\n" + emit_rust_dequant3_inline())
    return 0


def _cmd_verify_hadamard(args: argparse.Namespace) -> int:
    report = verify_hadamard_quant_invariants(bits=args.bits)
    print(
        f"HadamardQuantSpec: ok={report.ok} sorry={report.lean_has_sorry} "
        f"fwht4={report.fwht4_cases_checked} fwht8={report.fwht8_cases_checked} "
        f"margin_cases={report.router_margin_cases_checked}"
    )
    for m in (report.naive, report.hadamard, report.protected_q8):
        print(
            f"  [{m.method:12s} {m.bits}-bit] rel_L2={m.l2_rel_error:.4f} "
            f"max_err={m.max_abs_error:.4f} topk_overlap={m.topk_overlap_rate:.1%} "
            f"exact_topk={m.exact_topk_set_rate:.1%} formal_cert={m.formal_margin_certified_rate:.1%}"
        )
    if report.errors:
        for err in report.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1
    if args.emit_rust:
        print("\n" + emit_rust_fwht8_inline())
    return 0


def _cmd_verify_kv(args: argparse.Namespace) -> int:
    report = verify_kv_hadamard_invariants()
    model_spec = KVModelSpec.from_kind(args.model_kind)
    fp16_gb = (model_spec.fp16_kb_per_token * args.context * 1024.0) / 1e9
    print(
        f"KVCacheHadamardSpec: ok={report.ok} sorry={report.lean_has_sorry} "
        f"dot4={report.dot4_cases_checked} dot8={report.dot8_cases_checked} "
        f"bound={report.bound_cases_checked} argmax={report.argmax_cases_checked}"
    )
    print(f"  Model {model_spec.name} @ {args.context} tokens: FP16 KV = {fp16_gb:.3f} GB")
    for name in ("fp16_ref", "naive_3bit", "hadamard_3bit", "hadamard_4bit", "hybrid_sink_recent_had3"):
        m = report.metrics[name]
        est_gb = fp16_gb / m.compression_x
        print(
            f"  [{m.method:23s} {m.bits_effective:5.2f}b] x{m.compression_x:4.2f} (~{est_gb:.3f} GB) "
            f"attn_L2={m.attn_l2_rel_error:.4f} needle_top1={m.needle_top1_recall:.1%} cert={m.formal_certified_rate:.1%}"
        )
    if report.errors:
        for err in report.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1
    if args.emit_rust:
        print("\n" + emit_rust_kv_hadamard_dot8_inline())
    return 0


def _cmd_optimize_kv(args: argparse.Namespace) -> int:
    res = optimize_kv_policy_harness2(
        model_kind=args.model_kind,
        context_tokens=args.context,
        hardware=args.hardware,
        max_ctx_gb=args.max_ctx_gb,
        min_recall=args.min_recall,
    )
    b = res.baseline
    best = res.best
    p = best.policy
    print(
        f"KV Harness² Optimizer ({res.model_name}, {res.hardware}, ctx={res.context_tokens}, "
        f"max_ctx<={res.max_ctx_gb:.2f}GB, min_recall>={res.min_recall:.1%}):"
    )
    print(
        f"  Baseline FP16   : {b.fp16_ctx_gb:.3f} GB | recall={b.estimated_needle_recall:.1%}"
    )
    print(
        f"  Best Verified   : {best.compressed_ctx_gb:.3f} GB (x{best.compression_x:.2f}, saved={best.vram_saved_gb:.3f} GB, "
        f"+{best.extra_moe_slots_gained} MoE VRAM slots)"
    )
    print(
        f"  Policy          : sink={p.sink_tokens} recent={p.recent_tokens} "
        f"heavy_hitter={p.heavy_hitter_frac:.0%} middle={p.middle_bits}bit "
        f"hadamard={p.use_hadamard} evict={p.evict_tail_frac:.0%} "
        f"| recall={best.estimated_needle_recall:.1%} attn_L2={best.estimated_attn_l2_error:.4f}"
    )
    print(f"  Candidates      : tested={res.candidates_tested} rejected={res.candidates_rejected}")
    return 0 if best.fits_ctx_budget and best.estimated_needle_recall >= res.min_recall else 1


def _cmd_plan_252k(args: argparse.Namespace) -> int:
    rep = plan_q8_252k_harness2(
        context_tokens=args.context,
        hardware=args.hardware,
        min_recall=args.min_recall,
    )
    h = rep.harness_result
    p = h.best.policy
    print(
        f"KV252kBudgetSpec: ok={rep.ok} sorry={rep.lean_has_sorry} "
        f"joint_error_cases={rep.joint_error_cases_checked} ({rep.model_name} on {rep.hardware}, ctx={rep.context_tokens})"
    )
    print(
        f"  FP16 Baseline   : total_VRAM={rep.fp16_total_vram_gb:.3f} GB "
        f"(KV={h.baseline.fp16_ctx_gb:.3f} GB) fits={rep.fp16_fits_vram} vram_q8_slots={rep.fp16_vram_q8_slots}"
    )
    print(
        f"  Harness² Had+Q8 : KV={h.best.compressed_ctx_gb:.3f} GB (x{h.best.compression_x:.2f}, "
        f"recall={h.best.estimated_needle_recall:.1%}) -> total_VRAM={rep.compressed_total_vram_gb:.3f} GB "
        f"fits={rep.compressed_fits_vram}"
    )
    print(
        f"  Expert Tiering  : VRAM={rep.vram_q8_slots}/256 slots | RAM={rep.ram_q8_slots}/256 slots "
        f"| SSD={rep.ssd_q8_slots}/256 slots (VRAM+RAM={rep.vram_ram_coverage_pct:.1f}%)"
    )
    print(
        f"  Policy          : sink={p.sink_tokens} recent={p.recent_tokens} "
        f"heavy_hitter={p.heavy_hitter_frac:.0%} middle={p.middle_bits}bit hadamard={p.use_hadamard} "
        f"evict={p.evict_tail_frac:.0%} | Pod disk needed >= {rep.recommended_pod_disk_gb} GB"
    )
    if rep.errors:
        for err in rep.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1
    return 0


def _cmd_verify_clifford(args: argparse.Namespace) -> int:
    import json

    rep = verify_clifford_k2_invariants(
        context_tokens=args.context,
        num_candidates=args.candidates,
    )
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1

    cal = rep.calibration
    pl = rep.plan_256k
    print(
        f"CliffordK2Spec: ok={rep.ok} sorry={rep.lean_has_sorry} "
        f"oracle_cases={rep.double_clifford_oracle_cases} best_seeds=({cal.best_seed1}, {cal.best_seed2})"
    )
    for name in (
        "naive_2bit_g64",
        "single_hadamard_2bit_g64",
        "double_clifford_2bit_g64",
        "double_clifford_4bit_g64",
    ):
        m = cal.metrics[name]
        print(
            f"  [{m.method:25s} {m.bits_key}b G{m.group_size}] key={m.key_bytes_per_head:3d}B/head "
            f"coh={m.mean_coherence:.4f} attn_L2={m.attn_l2_rel_error:.4f} needle={m.needle_top1_recall:.1%}"
        )
    print(
        f"  256k KV Budget ({pl.context_tokens} tok): 1_KV_head_K2={pl.cold_key_l2_footprint_mb:.2f}MiB "
        f"(single_head<32MB_L2={pl.fits_32mb_l2_cache}) | 2_KV_heads_1_layer={pl.per_layer_2_kv_heads_mb:.2f}MiB | "
        f"full_model_K2={pl.full_model_keys_2bit_mb:.1f}MiB (fits_32MB_L2={pl.full_model_keys_fit_32mb_l2}) | "
        f"FP16={pl.fp16_model_ctx_gb:.2f}GB -> "
        f"K2V4={pl.clifford_k2v4_model_ctx_gb:.2f}GB (x{pl.compression_k2v4_vs_fp16:.2f}), "
        f"K2V2={pl.clifford_k2v2_model_ctx_gb:.2f}GB (x{pl.compression_k2v2_vs_fp16:.2f})"
    )
    if rep.errors:
        for err in rep.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1
    return 0


def _cmd_eval_quality(args: argparse.Namespace) -> int:
    load_dotenv()
    llm_cfg = LLMConfig.from_env(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )
    dry_run = bool(args.dry_run)
    is_local = "127.0.0.1" in llm_cfg.base_url or "localhost" in llm_cfg.base_url
    if not dry_run and not llm_cfg.api_key and not is_local:
        print("No API key or localhost endpoint configured; running eval-quality in offline --dry-run mode.")
        dry_run = True

    llm_client: LLMClient = (
        MockQualityLLMClient() if dry_run else OpenAICompatibleClient(llm_cfg)
    )
    harness_cfg = HarnessConfig.load(Path(args.harness)) if args.harness else None
    summary = QualityHarnessLoop(
        llm_client=llm_client,
        runs_dir=Path(args.runs_dir),
        max_attempts=args.max_attempts,
        harness_config=harness_cfg,
    ).run()

    print(
        f"Quality Eval ({'dry-run' if dry_run else llm_cfg.model}): "
        f"one-shot={summary.oneshot_passed}/{summary.tasks_total} ({summary.oneshot_pass_rate:.1%}) -> "
        f"Harness2 verified={summary.verified_passed}/{summary.tasks_total} ({summary.verified_pass_rate:.1%})"
    )
    print(f"  Run dir : {summary.run_dir}")
    for res in summary.results:
        status = "PASS" if res.verified_passed else "FAIL"
        print(
            f"  - [{status}] {res.task_id:22s} oneshot={res.oneshot_passed} "
            f"attempts={res.attempts_used} tokens={res.prompt_tokens}+{res.completion_tokens}"
        )
    if args.export_rlvr:
        written = export_quality_rlvr(summary, Path(args.export_rlvr))
        print(f"  RLVR exported : {written} verified trajectories -> {args.export_rlvr}")
    return 0 if summary.verified_passed > 0 else 1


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
        "--multi-agent",
        action="store_true",
        help="Enable Architect + Critic + Prover team and LemmaWiki feedback.",
    )
    p_run.add_argument("--architect-model", default=None, help="Optional model for Architect role.")
    p_run.add_argument("--critic-model", default=None, help="Optional model for Critic role.")
    p_run.add_argument("--wiki-path", default=None, help="Optional shared lemma_wiki.json path.")
    p_run.add_argument("--harness", default=None, help="Path to active_harness.json from Harness².")
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Use deterministic mock LLM and mock verifier without Lean/network.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_status = sub.add_parser("status", help="Show summary metrics for a completed or active run.")
    p_status.add_argument("--run-dir", required=True, help="Path to a runs/<run_id> directory.")
    p_status.set_defaults(func=_cmd_status)

    p_install = sub.add_parser(
        "install-challenges",
        help="Install openquantum mini-challenges into a formal-quantum-computation checkout.",
    )
    p_install.add_argument(
        "--fqc-dir",
        default="vendor/formal-quantum-computation",
        help="Path to formal-quantum-computation checkout (default: vendor/formal-quantum-computation).",
    )
    p_install.add_argument("--challenges-dir", default="challenges", help="Source challenges directory.")
    p_install.set_defaults(func=_cmd_install_challenges)

    p_export = sub.add_parser(
        "export-dataset",
        help="Export runs/**/trace.jsonl into an RLVR JSONL training dataset.",
    )
    p_export.add_argument("--runs-dir", default="runs", help="Directory containing run folders.")
    p_export.add_argument("--out", required=True, help="Output JSONL file path.")
    p_export.add_argument("--verified-only", action="store_true", help="Keep only verified steps.")
    p_export.set_defaults(func=_cmd_export_dataset)

    p_board = sub.add_parser(
        "leaderboard",
        help="Aggregate verified runs into leaderboard JSON and Markdown.",
    )
    p_board.add_argument("--runs-dir", default="runs", help="Directory containing run folders.")
    p_board.add_argument(
        "--results",
        default="leaderboard/results.json",
        help="Path to leaderboard results JSON.",
    )
    p_board.add_argument(
        "--out",
        default="leaderboard/LEADERBOARD.md",
        help="Output Markdown leaderboard path.",
    )
    p_board.set_defaults(func=_cmd_leaderboard)

    p_qasm = sub.add_parser(
        "export-qasm",
        help="Export a Lean 4 quantum circuit file to OpenQASM 3.0.",
    )
    p_qasm.add_argument("--lean", required=True, help="Path to Lean 4 source file.")
    p_qasm.add_argument("--out", default=None, help="Output .qasm path (defaults to stdout).")
    p_qasm.add_argument("--qubits", type=int, default=None, help="Override qubit register size.")
    p_qasm.set_defaults(func=_cmd_export_qasm)

    p_serve = sub.add_parser(
        "serve",
        help="Launch the live local web dashboard for runs, LemmaWiki, and OpenQASM 3.",
    )
    p_serve.add_argument("--runs-dir", default="runs", help="Directory containing run folders.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_serve.add_argument(
        "--leaderboard",
        default="leaderboard/results.json",
        help="Optional leaderboard JSON path.",
    )
    p_serve.add_argument("--open", action="store_true", help="Open dashboard in browser.")
    p_serve.set_defaults(func=_cmd_serve)

    p_demo = sub.add_parser(
        "demo",
        help="Run an instant offline multi-agent demo (no API key or Lean required).",
    )
    p_demo.add_argument("--iters", type=int, default=4, help="Demo iterations (default: 4).")
    p_demo.add_argument("--runs-dir", default="runs", help="Directory for run artifacts.")
    p_demo.set_defaults(func=_cmd_demo)

    p_go = sub.add_parser(
        "go",
        help="Short launcher: installs challenges, loads .env, and runs multi-agent discovery.",
    )
    p_go.add_argument(
        "--target",
        choices=sorted(_GO_TARGETS.keys()),
        default="sbox4",
        help="Challenge shortcut (default: sbox4).",
    )
    p_go.add_argument("--iters", type=int, default=6, help="Maximum iterations (default: 6).")
    p_go.add_argument("--runs-dir", default="runs", help="Directory for run artifacts.")
    p_go.add_argument("--model", default=None, help="Override model from .env.")
    p_go.add_argument("--base-url", default=None, help="Override base URL from .env.")
    p_go.add_argument("--api-key", default=None, help="Override API key from .env.")
    p_go.add_argument("--comparator", action="store_true", help="Also run lake comparator.")
    p_go.set_defaults(func=_cmd_go)

    p_ui = sub.add_parser(
        "ui",
        help="Shortcut for `serve --host 0.0.0.0` (Codespaces / Pod ready).",
    )
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_ui.add_argument("--runs-dir", default="runs", help="Directory containing run folders.")
    p_ui.set_defaults(func=_cmd_ui)

    p_eh = sub.add_parser(
        "evolve-harness",
        help="Run Harness² Weakness Mining -> Propose -> Probe -> Compose evolution.",
    )
    p_eh.add_argument(
        "--challenge",
        default="challenges/crypto/MiniSBox4ConstCost.json",
        help="Path to ChallengeJson file.",
    )
    p_eh.add_argument("--fqc-dir", default=None, help="Path to formal-quantum-computation checkout.")
    p_eh.add_argument("--runs-dir", default="runs", help="Directory containing prior runs.")
    p_eh.add_argument("--harness-dir", default="harness", help="Directory for active_harness.json & probes.")
    p_eh.add_argument("--generations", type=int, default=1, help="Number of evolution generations.")
    p_eh.add_argument("--probe-iters", type=int, default=3, help="Discovery iterations per probe.")
    p_eh.add_argument("--model", default=None, help="LLM model name.")
    p_eh.add_argument("--base-url", default=None, help="OpenAI-compatible base URL.")
    p_eh.add_argument("--api-key", default=None, help="API key.")
    p_eh.add_argument("--use-comparator", action="store_true", help="Run lake comparator during probes.")
    p_eh.add_argument("--dry-run", action="store_true", help="Run offline with deterministic mocks.")
    p_eh.set_defaults(func=_cmd_evolve_harness)

    p_ev = sub.add_parser(
        "evolve",
        help="Short launcher for Harness² self-improvement (auto-reads .env, falls back to dry-run).",
    )
    p_ev.add_argument(
        "--target",
        choices=sorted(_GO_TARGETS.keys()),
        default="sbox4",
        help="Challenge shortcut (default: sbox4).",
    )
    p_ev.add_argument("--generations", type=int, default=1, help="Evolution generations (default: 1).")
    p_ev.add_argument("--probe-iters", type=int, default=3, help="Iterations per probe (default: 3).")
    p_ev.add_argument("--runs-dir", default="runs", help="Directory containing prior runs.")
    p_ev.add_argument("--harness-dir", default="harness", help="Harness output directory.")
    p_ev.add_argument("--model", default=None, help="Override model from .env.")
    p_ev.add_argument("--base-url", default=None, help="Override base URL from .env.")
    p_ev.add_argument("--api-key", default=None, help="Override API key from .env.")
    p_ev.add_argument("--comparator", action="store_true", help="Run lake comparator during probes.")
    p_ev.add_argument("--dry-run", action="store_true", help="Force offline mock mode.")
    p_ev.set_defaults(func=_cmd_evolve)

    p_bl = sub.add_parser(
        "bench-laptop",
        help="Measure baseline LookAtMyQuant & Magnitude performance on 8GB VRAM / 16GB RAM / NVMe.",
    )
    p_bl.add_argument(
        "--hardware",
        choices=("laptop8", "desktop8", "desktop12"),
        default="laptop8",
        help="Target PC hardware preset (default: laptop8).",
    )
    p_bl.set_defaults(func=_cmd_bench_laptop)

    p_opt = sub.add_parser(
        "optimize-llm",
        help="Optimize LookAtMyQuant allocator or Magnitude MoE prefetch/cache for 8GB/12GB VRAM.",
    )
    p_opt.add_argument(
        "--target",
        choices=("allocator", "prefetch"),
        default="prefetch",
        help="Target component to optimize (default: prefetch).",
    )
    p_opt.add_argument("--iters", type=int, default=4, help="Optimization iterations (default: 4).")
    p_opt.add_argument(
        "--hardware",
        choices=("laptop8", "desktop8", "desktop12"),
        default="laptop8",
        help="Target hardware preset (default: laptop8).",
    )
    p_opt.add_argument("--trace", default=None, help="Optional real MoE routing trace JSONL path.")
    p_opt.add_argument("--runs-dir", default="runs", help="Directory for run artifacts.")
    p_opt.add_argument("--model", default=None, help="Override model from .env.")
    p_opt.add_argument("--base-url", default=None, help="Override base URL from .env.")
    p_opt.add_argument("--api-key", default=None, help="Override API key from .env.")
    p_opt.add_argument("--dry-run", action="store_true", help="Run offline with deterministic mocks.")
    p_opt.set_defaults(func=_cmd_optimize_llm)

    p_mg = sub.add_parser(
        "mine-gpu",
        help="Mine real-GPU RunPod benchmarks/logs and optionally evolve GPU Harness².",
    )
    p_mg.add_argument("--benchmarks-dir", default="benchmarks", help="Directory containing real-GPU JSONs.")
    p_mg.add_argument("--logs-dir", default=None, help="Optional directory containing Magnitude .log files.")
    p_mg.add_argument("--vram-budget-gb", type=float, default=7.2, help="Strict VRAM budget in GB (default: 7.2).")
    p_mg.add_argument("--evolve", action="store_true", help="Run one Harness² Propose-Probe-Compose step.")
    p_mg.add_argument("--harness-dir", default="harness", help="Directory for GPU Harness² state.")
    p_mg.add_argument("--target", choices=("allocator", "prefetch"), default="prefetch", help="Inference target.")
    p_mg.add_argument(
        "--hardware",
        choices=("laptop8", "desktop8", "desktop12"),
        default="laptop8",
        help="Hardware profile.",
    )
    p_mg.add_argument("--probe-iters", type=int, default=3, help="Iterations per Harness² probe.")
    p_mg.add_argument("--model", default=None, help="Override LLM model.")
    p_mg.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL.")
    p_mg.add_argument("--api-key", default=None, help="Override API key.")
    p_mg.add_argument("--dry-run", action="store_true", help="Run evolution offline with deterministic mocks.")
    p_mg.set_defaults(func=_cmd_mine_gpu)

    p_vd = sub.add_parser(
        "verify-dequant",
        help="Verify formal 3-bit dequantization spec invariants and emit CUDA/Rust helpers.",
    )
    p_vd.add_argument("--emit-cuda", action="store_true", help="Print verified CUDA __device__ inline kernel.")
    p_vd.add_argument("--emit-rust", action="store_true", help="Print verified Rust #[inline(always)] kernel.")
    p_vd.set_defaults(func=_cmd_verify_dequant)

    p_vh = sub.add_parser(
        "verify-hadamard",
        help="Verify Lean 4 Walsh-Hadamard rotation & MoE Top-K router preservation invariants.",
    )
    p_vh.add_argument("--bits", type=int, choices=(3, 4), default=3, help="Quantization bit-width (default: 3).")
    p_vh.add_argument("--emit-rust", action="store_true", help="Print verified Rust #[inline(always)] FWHT-8 helper.")
    p_vh.set_defaults(func=_cmd_verify_hadamard)

    p_eq = sub.add_parser(
        "eval-quality",
        help="Benchmark raw one-shot vs Harness² verified repair quality on coding/math/MoE tasks.",
    )
    p_eq.add_argument("--max-attempts", type=int, default=3, help="Max repair attempts per task (default: 3).")
    p_eq.add_argument("--runs-dir", default="runs/quality", help="Directory for quality evaluation traces.")
    p_eq.add_argument("--export-rlvr", default=None, help="Optional output JSONL path for verified RLVR records.")
    p_eq.add_argument("--harness", default=None, help="Optional active_harness.json path.")
    p_eq.add_argument("--model", default=None, help="Override model name.")
    p_eq.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (e.g. local Magnitude).")
    p_eq.add_argument("--api-key", default=None, help="API key (optional for localhost endpoints).")
    p_eq.add_argument("--dry-run", action="store_true", help="Use deterministic quantized mock LLM.")
    p_eq.set_defaults(func=_cmd_eval_quality)

    p_vk = sub.add_parser(
        "verify-kv",
        help="Verify Lean 4 Hadamard KV-cache dot-product invariance and Needle recall.",
    )
    p_vk.add_argument("--context", type=int, default=65536, help="Context window tokens (default: 65536).")
    p_vk.add_argument(
        "--hardware",
        choices=("laptop8", "desktop8", "desktop12"),
        default="laptop8",
        help="Target hardware preset (default: laptop8).",
    )
    p_vk.add_argument(
        "--model-kind",
        choices=("qwen4_35b", "qwen4_35b_q8", "dense_32b"),
        default="qwen4_35b",
        help="Model KV-cache sizing profile (default: qwen4_35b).",
    )
    p_vk.add_argument("--emit-rust", action="store_true", help="Print verified Rust KV Hadamard dot8 kernel.")
    p_vk.set_defaults(func=_cmd_verify_kv)

    p_ok = sub.add_parser(
        "optimize-kv",
        help="Optimize Hadamard + Sinks/Recent/Heavy-Hitter KV-cache compression via Harness².",
    )
    p_ok.add_argument("--context", type=int, default=65536, help="Context window tokens (default: 65536).")
    p_ok.add_argument(
        "--hardware",
        choices=("laptop8", "desktop8", "desktop12"),
        default="laptop8",
        help="Target hardware preset (default: laptop8).",
    )
    p_ok.add_argument(
        "--model-kind",
        choices=("qwen4_35b", "qwen4_35b_q8", "dense_32b"),
        default="qwen4_35b",
        help="Model KV-cache sizing profile (default: qwen4_35b).",
    )
    p_ok.add_argument("--max-ctx-gb", type=float, default=0.60, help="Max KV-cache VRAM budget in GB (default: 0.60).")
    p_ok.add_argument("--min-recall", type=float, default=0.98, help="Minimum Needle top-1 recall (default: 0.98).")
    p_ok.set_defaults(func=_cmd_optimize_kv)

    p_p252 = sub.add_parser(
        "plan-252k",
        help="Verify Qwen4-35B Q8_0 @ 252k context feasibility on 12 GB VRAM / 32 GB RAM via Lean 4 + Harness².",
    )
    p_p252.add_argument("--context", type=int, default=258048, help="Context tokens (default: 258048 = 252k).")
    p_p252.add_argument(
        "--hardware",
        choices=("desktop12", "laptop8"),
        default="desktop12",
        help="Target hardware preset (default: desktop12).",
    )
    p_p252.add_argument("--min-recall", type=float, default=0.98, help="Minimum Needle top-1 recall (default: 0.98).")
    p_p252.set_defaults(func=_cmd_plan_252k)

    p_vc = sub.add_parser(
        "verify-clifford",
        help="Verify Lean 4 Double-Hadamard Clifford invariants, 2-bit G64 simulator, and 256k L2 cache plan.",
    )
    p_vc.add_argument("--context", type=int, default=262144, help="Context tokens (default: 262144 = 256k).")
    p_vc.add_argument("--candidates", type=int, default=12, help="Clifford seed pairs to benchmark (default: 12).")
    p_vc.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_vc.set_defaults(func=_cmd_verify_clifford)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
