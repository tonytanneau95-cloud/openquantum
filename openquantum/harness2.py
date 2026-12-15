"""Harness² recursive self-improvement engine (Weakness Mining -> Propose -> Probe -> Compose)."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openquantum.config import ChallengeConfig, RunConfig
from openquantum.gpu_telemetry import GpuWeaknessReport
from openquantum.lean_verifier import Verifier
from openquantum.llm import LLMClient, LLMResponse


@dataclass(frozen=True)
class RoutingPolicy:
    """Role-based model routing and failure-escalation configuration."""

    initial_model: str = ""
    repair_model: str = ""
    architect_model: str = ""
    critic_model: str = ""
    escalate_after_failures: int = 2


@dataclass(frozen=True)
class HarnessConfig:
    """Mutable scaffolding configuration evolved by Harness²."""

    version: int = 1
    system_addendum: str = ""
    tactic_hints: list[str] = field(default_factory=list)
    architect_guidelines: list[str] = field(default_factory=list)
    max_consecutive_repairs: int = 3
    population_size: int = 3
    temperature: float = 0.4
    routing: RoutingPolicy = field(default_factory=RoutingPolicy)

    @classmethod
    def default(cls) -> HarnessConfig:
        """Return the baseline default HarnessConfig."""
        return cls()

    def save(self, path: Path) -> None:
        """Persist configuration to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> HarnessConfig:
        """Load configuration from JSON."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        routing_raw = raw.get("routing") or {}
        routing = RoutingPolicy(
            initial_model=str(routing_raw.get("initial_model") or ""),
            repair_model=str(routing_raw.get("repair_model") or ""),
            architect_model=str(routing_raw.get("architect_model") or ""),
            critic_model=str(routing_raw.get("critic_model") or ""),
            escalate_after_failures=int(routing_raw.get("escalate_after_failures") or 2),
        )
        return cls(
            version=int(raw.get("version") or 1),
            system_addendum=str(raw.get("system_addendum") or ""),
            tactic_hints=[str(x) for x in raw.get("tactic_hints") or []],
            architect_guidelines=[str(x) for x in raw.get("architect_guidelines") or []],
            max_consecutive_repairs=int(raw.get("max_consecutive_repairs") or 3),
            population_size=int(raw.get("population_size") or 3),
            temperature=float(raw.get("temperature") if raw.get("temperature") is not None else 0.4),
            routing=routing,
        )

    def render_system_prompt(self, base_prompt: str) -> str:
        """Compose the effective system prompt from base instructions + evolved harness hints."""
        parts = [base_prompt.strip()]
        if self.system_addendum.strip():
            parts.append("\nEvolved Harness² Directives:\n" + self.system_addendum.strip())
        if self.tactic_hints:
            hints = "\n".join(f"- {h}" for h in self.tactic_hints)
            parts.append("\nPreferred Lean 4 & Quantum Circuit Tactics:\n" + hints)
        return "\n".join(parts) + "\n"


@dataclass(frozen=True)
class WeaknessReport:
    """Aggregated failure and bottleneck summary mined from `trace.jsonl` logs."""

    runs_analyzed: int
    total_iters: int
    verified_iters: int
    admission_rate: float
    best_cost: int | None
    failure_stages: dict[str, int]
    top_error_patterns: list[str]


def mine_weaknesses(runs_dir: Path) -> WeaknessReport:
    """Scan `runs_dir/**/trace.jsonl` to identify failure stages and common Lean errors."""
    runs_root = Path(runs_dir)
    trace_files = sorted(runs_root.rglob("trace.jsonl")) if runs_root.exists() else []

    total_iters = 0
    verified_iters = 0
    best_cost: int | None = None
    stages: Counter[str] = Counter()
    errors: Counter[str] = Counter()

    for tf in trace_files:
        for raw_line in tf.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            total_iters += 1
            if rec.get("ok"):
                verified_iters += 1
                cost = rec.get("cost")
                if isinstance(cost, int) and (best_cost is None or cost < best_cost):
                    best_cost = cost
            else:
                stage = str(rec.get("stage") or "unknown")
                stages[stage] += 1
                for d in rec.get("diagnostics") or []:
                    msg = str(d.get("message") or "").splitlines()[0].strip()
                    if msg:
                        errors[msg[:120]] += 1
                if not rec.get("diagnostics") and rec.get("raw_output"):
                    first = str(rec["raw_output"]).splitlines()[0].strip()
                    if first:
                        errors[first[:120]] += 1

    admission_rate = (verified_iters / total_iters) if total_iters > 0 else 0.0
    top_errors = [f"{msg} (x{cnt})" for msg, cnt in errors.most_common(5)]
    return WeaknessReport(
        runs_analyzed=len(trace_files),
        total_iters=total_iters,
        verified_iters=verified_iters,
        admission_rate=round(admission_rate, 4),
        best_cost=best_cost,
        failure_stages=dict(stages),
        top_error_patterns=top_errors,
    )


@dataclass(frozen=True)
class HarnessMetrics:
    """Empirical probe metrics used by Harness² to decide adoption."""

    admission_rate: float
    best_cost: int | None
    tokens_per_verified: float
    verified_count: int
    total_iters: int

    def composite_score(self) -> float:
        """Deterministic scalar reward balancing admission rate, circuit cost, and token efficiency."""
        cost_bonus = (
            (1_000_000.0 / (self.best_cost + 100_000.0)) * 20.0
            if self.best_cost is not None and self.best_cost > 0
            else 0.0
        )
        token_penalty = min(self.tokens_per_verified / 100_000.0, 5.0)
        return round(self.admission_rate * 100.0 + cost_bonus - token_penalty, 4)


@dataclass(frozen=True)
class ExperienceEntry:
    """Recorded Propose-Probe-Compose experiment in the persistent Experience Library."""

    generation: int
    hypothesis: str
    mutation_summary: str
    baseline_score: float
    probe_score: float
    baseline_cost: int | None
    probe_cost: int | None
    adopted: bool
    timestamp: str


class ExperienceLibrary:
    """Persists past harness mutations and their empirical probe outcomes."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: list[ExperienceEntry] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries = [ExperienceEntry(**item) for item in raw]

    def append(self, entry: ExperienceEntry) -> None:
        self.entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([asdict(e) for e in self.entries], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def render_recent(self, limit: int = 5) -> list[str]:
        out: list[str] = []
        for e in self.entries[-limit:]:
            verdict = "ADOPTED" if e.adopted else "REJECTED"
            out.append(
                f"Gen {e.generation} [{verdict}] {e.mutation_summary} "
                f"(score {e.baseline_score} -> {e.probe_score})"
            )
        return out


HARNESS2_PROPOSER_PROMPT = """You are the Harness² Meta-Optimizer for google-deepmind/formal-quantum-computation (Lean 4.35.0).

Your job is to improve the agent scaffolding (NOT model weights) based on mined execution weaknesses and prior experiments.
Propose a concise JSON mutation object with any of these keys:
{
  "hypothesis": "short reason why this scaffolding change improves verification rate or lowers Q*T cost",
  "system_addendum": "concise directive appended to the prover system prompt",
  "add_tactic_hints": ["hint 1", "hint 2"],
  "add_architect_guidelines": ["guideline 1"],
  "max_consecutive_repairs": 3,
  "temperature": 0.3,
  "escalate_after_failures": 2
}

Return ONLY valid JSON (optionally inside a ```json ... ``` block).
"""


def _parse_json_patch(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidate = max(fenced, key=len).strip() if fenced else text.strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Proposer output did not contain valid JSON.")
        parsed = json.loads(candidate[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Proposer JSON must be an object.")
    return parsed


def apply_mutation_patch(base: HarnessConfig, patch: dict[str, Any]) -> tuple[HarnessConfig, str]:
    """Safely apply and clamp a proposer JSON patch onto `base`, returning `(new_cfg, summary)`."""
    addendum = str(patch.get("system_addendum") or base.system_addendum).strip()

    tactic_hints = list(base.tactic_hints)
    for item in patch.get("add_tactic_hints") or []:
        s = str(item).strip()
        if s and s not in tactic_hints:
            tactic_hints.append(s)

    arch_guidelines = list(base.architect_guidelines)
    for item in patch.get("add_architect_guidelines") or []:
        s = str(item).strip()
        if s and s not in arch_guidelines:
            arch_guidelines.append(s)

    raw_repairs = patch.get("max_consecutive_repairs", base.max_consecutive_repairs)
    max_repairs = max(1, min(6, int(raw_repairs)))

    raw_temp = patch.get("temperature", base.temperature)
    temperature = max(0.0, min(1.0, float(raw_temp)))

    raw_esc = patch.get("escalate_after_failures", base.routing.escalate_after_failures)
    escalate = max(1, min(5, int(raw_esc)))

    new_routing = RoutingPolicy(
        initial_model=base.routing.initial_model,
        repair_model=base.routing.repair_model,
        architect_model=base.routing.architect_model,
        critic_model=base.routing.critic_model,
        escalate_after_failures=escalate,
    )
    new_cfg = HarnessConfig(
        version=base.version + 1,
        system_addendum=addendum,
        tactic_hints=tactic_hints,
        architect_guidelines=arch_guidelines,
        max_consecutive_repairs=max_repairs,
        population_size=base.population_size,
        temperature=temperature,
        routing=new_routing,
    )

    changes: list[str] = []
    if len(tactic_hints) > len(base.tactic_hints):
        changes.append(f"+{len(tactic_hints) - len(base.tactic_hints)} tactic_hints")
    if len(arch_guidelines) > len(base.architect_guidelines):
        changes.append(f"+{len(arch_guidelines) - len(base.architect_guidelines)} arch_guidelines")
    if addendum != base.system_addendum and addendum:
        changes.append("updated system_addendum")
    if max_repairs != base.max_consecutive_repairs:
        changes.append(f"max_repairs={max_repairs}")
    if escalate != base.routing.escalate_after_failures:
        changes.append(f"escalate={escalate}")
    summary = ", ".join(changes) if changes else f"v{new_cfg.version} parameter tune"
    return new_cfg, summary


class Harness2Engine:
    """Runs Weakness Mining -> Propose -> Probe -> Compose over `DiscoveryLoop`."""

    def __init__(
        self,
        *,
        challenge: ChallengeConfig,
        challenge_path: Path,
        fqc_dir: Path,
        harness_dir: Path,
        runs_dir: Path,
        proposer_llm: LLMClient,
        probe_llm_factory: Callable[[], LLMClient],
        verifier: Verifier,
        use_comparator: bool = False,
        probe_iters: int = 3,
        dry_run: bool = False,
    ) -> None:
        self.challenge = challenge
        self.challenge_path = Path(challenge_path)
        self.fqc_dir = Path(fqc_dir)
        self.harness_dir = Path(harness_dir)
        self.runs_dir = Path(runs_dir)
        self.proposer_llm = proposer_llm
        self.probe_llm_factory = probe_llm_factory
        self.verifier = verifier
        self.use_comparator = use_comparator
        self.probe_iters = max(1, probe_iters)
        self.dry_run = dry_run

        self.active_path = self.harness_dir / "active_harness.json"
        self.exp_library = ExperienceLibrary(self.harness_dir / "experience_library.json")

    def load_or_init_config(self) -> HarnessConfig:
        if self.active_path.exists():
            return HarnessConfig.load(self.active_path)
        cfg = HarnessConfig.default()
        cfg.save(self.active_path)
        return cfg

    def run_probe(self, cfg: HarnessConfig, probe_runs_dir: Path) -> HarnessMetrics:
        from openquantum.loop import DiscoveryLoop

        client = self.probe_llm_factory()
        run_cfg = RunConfig(
            fqc_dir=self.fqc_dir,
            challenge_path=self.challenge_path,
            runs_dir=probe_runs_dir,
            max_iters=self.probe_iters,
            use_comparator=self.use_comparator,
            dry_run=self.dry_run,
        )
        summary = DiscoveryLoop(
            challenge=self.challenge,
            run_config=run_cfg,
            llm_client=client,
            verifier=self.verifier,
            enable_multi_agent=True,
            harness_config=cfg,
        ).run()

        total_tokens = summary.total_prompt_tokens + summary.total_completion_tokens
        admission = (summary.verified_count / summary.iterations) if summary.iterations > 0 else 0.0
        tok_per_ver = (
            total_tokens / summary.verified_count
            if summary.verified_count > 0
            else float(total_tokens or 100_000)
        )
        return HarnessMetrics(
            admission_rate=round(admission, 4),
            best_cost=summary.best_cost,
            tokens_per_verified=round(tok_per_ver, 1),
            verified_count=summary.verified_count,
            total_iters=summary.iterations,
        )

    def _build_proposer_prompt(self, active: HarnessConfig, weakness: WeaknessReport) -> str:
        exp_lines = self.exp_library.render_recent()
        parts = [
            f"Challenge: `{self.challenge.challenge_module}`",
            f"Active harness version: v{active.version}",
            f"Active tactic_hints: {active.tactic_hints}",
            f"Active architect_guidelines: {active.architect_guidelines}",
            "",
            "Weakness Mining Report:",
            f"- Runs analyzed: {weakness.runs_analyzed}",
            f"- Admission rate: {weakness.admission_rate:.1%} ({weakness.verified_iters}/{weakness.total_iters})",
            f"- Best cost so far: {weakness.best_cost}",
            f"- Failure stages: {weakness.failure_stages}",
            f"- Top error patterns: {weakness.top_error_patterns}",
        ]
        if exp_lines:
            parts.extend(["", "Recent Harness² experiments:"] + [f"- {line}" for line in exp_lines])
        parts.append("\nPropose a targeted JSON mutation to improve score and lower circuit cost.")
        return "\n".join(parts)

    def evolve(self, generations: int = 1) -> list[ExperienceEntry]:
        """Run `generations` iterations of Weakness Mining -> Propose -> Probe -> Compose."""
        active_cfg = self.load_or_init_config()
        probes_root = self.harness_dir / "probes"

        print(f"=== Harness² Evolution (v{active_cfg.version}, {generations} generation(s)) ===")
        baseline_metrics = self.run_probe(active_cfg, probes_root / f"baseline_v{active_cfg.version}")
        baseline_score = baseline_metrics.composite_score()
        print(
            f"[baseline v{active_cfg.version}] score={baseline_score} "
            f"admission={baseline_metrics.admission_rate:.1%} best_cost={baseline_metrics.best_cost}"
        )

        weakness = mine_weaknesses(self.runs_dir)
        if weakness.total_iters == 0:
            weakness = mine_weaknesses(probes_root)

        results: list[ExperienceEntry] = []
        for gen in range(1, generations + 1):
            prop_prompt = self._build_proposer_prompt(active_cfg, weakness)
            prop_resp = self.proposer_llm.generate(HARNESS2_PROPOSER_PROMPT, prop_prompt)
            patch = _parse_json_patch(prop_resp.content)
            hypothesis = str(patch.get("hypothesis") or "Harness mutation")
            candidate_cfg, summary_txt = apply_mutation_patch(active_cfg, patch)

            probe_metrics = self.run_probe(
                candidate_cfg, probes_root / f"gen_{gen:02d}_v{candidate_cfg.version}"
            )
            probe_score = probe_metrics.composite_score()

            cost_improved = (
                probe_metrics.best_cost is not None
                and (baseline_metrics.best_cost is None or probe_metrics.best_cost < baseline_metrics.best_cost)
            )
            adopted = (probe_score > baseline_score) or (
                probe_score == baseline_score and cost_improved
            )

            entry = ExperienceEntry(
                generation=gen,
                hypothesis=hypothesis,
                mutation_summary=summary_txt,
                baseline_score=baseline_score,
                probe_score=probe_score,
                baseline_cost=baseline_metrics.best_cost,
                probe_cost=probe_metrics.best_cost,
                adopted=adopted,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            self.exp_library.append(entry)
            results.append(entry)

            verdict = f"ADOPTED (v{candidate_cfg.version})" if adopted else "REJECTED"
            print(
                f"[gen {gen}/{generations}] {verdict} score={baseline_score}->{probe_score} "
                f"cost={baseline_metrics.best_cost}->{probe_metrics.best_cost} ({summary_txt})"
            )

            if adopted:
                active_cfg = candidate_cfg
                active_cfg.save(self.active_path)
                baseline_metrics = probe_metrics
                baseline_score = probe_score
                weakness = mine_weaknesses(probes_root)

        return results


GPU_HARNESS2_PROPOSER_PROMPT = """You are the Harness² Meta-Optimizer for 8 GB VRAM / 16 GB RAM MoE LLM inference (`lookatmyquant` CUDA/Python + `magnitude` Rust/CUDA).

Based on real-GPU telemetry (`tok/s`, `peak_vram_gb`, `gpu_hits`, `evicted_reread`, `b_wait_ms`) and prior experiments, propose a JSON mutation to guide inference optimization agents:
{
  "hypothesis": "why this scaffolding change improves tok/s while keeping VRAM <= 7.2 GB",
  "system_addendum": "concise directive appended to the inference optimizer system prompt",
  "add_tactic_hints": ["concrete kernel/cache tactic 1", "tactic 2"],
  "add_architect_guidelines": ["architecture rule 1"],
  "max_consecutive_repairs": 3,
  "temperature": 0.3,
  "escalate_after_failures": 2
}

Return ONLY valid JSON (optionally inside a ```json ... ``` block).
"""


class MockGpuProposerLLM:
    """Deterministic telemetry-guided proposer for offline `--dry-run` GPU Harness² evolution."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        has_lamq = "LookAtMyQuant" in user_prompt
        hints = [
            "Use O(1) frequency-bucketed LFU+LRU eviction for both VRAM and host RAM expert caches.",
            "Predict layer+1 cold experts via co-activation frequency and skip experts already resident in VRAM.",
        ]
        if has_lamq:
            hints.append(
                "Avoid torch.Tensor.pin_memory() per cold expert (cuMemHostAlloc stall); batch VRAM-resident experts via MoESideGEMV."
            )
        patch = {
            "hypothesis": "Real-GPU telemetry shows cache misses and Python dispatch dominate decode latency under 7.2 GB VRAM.",
            "system_addendum": "Prioritize LFU+LRU O(1) cache residency, co-activation prefetching, and CPU cold offload without exceeding 7.2 GB VRAM.",
            "add_tactic_hints": hints,
            "add_architect_guidelines": [
                "Target Magnitude evicted_reread=0 and LookAtMyQuant zero per-expert Python loop overhead."
            ],
            "max_consecutive_repairs": 3,
            "temperature": 0.3,
            "escalate_after_failures": 2,
        }
        return LLMResponse(
            content=f"```json\n{json.dumps(patch, indent=2)}\n```\n",
            prompt_tokens=180,
            completion_tokens=110,
            model="mock-gpu-proposer",
        )


def _harness_guided_dry_run_client(target: str, cfg: HarnessConfig) -> LLMClient:
    """Offline probe client whose optimization strength reflects Harness² directives."""
    from openquantum.inference_loop import MockInferenceLLMClient

    base = MockInferenceLLMClient(target=target)
    if not cfg.tactic_hints and not cfg.system_addendum:
        return base

    class _GuidedMock:
        def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            if "Critic" in system_prompt or "Architect" in system_prompt:
                return base.generate(system_prompt, user_prompt)
            if target == "allocator":
                code = (
                    "def build_plan(profile_dict, model_dict):\n"
                    "    return {\n"
                    "        'hot_fraction': 0.50, 'warm_fraction': 0.42,\n"
                    "        'hot_bpw': 3.5, 'warm_bpw': 3.0, 'cold_bpw': 2.0,\n"
                    "        'use_mtp': True, 'use_cpu_cold_compute': True, 'kv_8bit': True,\n"
                    "    }\n"
                )
            else:
                code = (
                    "from collections import defaultdict\n"
                    "class MoECachePolicy:\n"
                    "    def __init__(self):\n"
                    "        self.freq = defaultdict(int)\n"
                    "        self.last = {}\n"
                    "        self.co = defaultdict(lambda: defaultdict(int))\n"
                    "        self.prev_layer_experts = {}\n"
                    "    def on_access(self, layer, expert_id, step):\n"
                    "        key = (layer, expert_id)\n"
                    "        self.freq[key] += 1\n"
                    "        self.last[key] = step\n"
                    "        if layer > 0:\n"
                    "            for pe in self.prev_layer_experts.get(layer - 1, []):\n"
                    "                self.co[(layer - 1, pe)][expert_id] += 1\n"
                    "        cur = self.prev_layer_experts.setdefault(layer, [])\n"
                    "        cur.append(expert_id)\n"
                    "        if len(cur) > 8:\n"
                    "            del cur[:-8]\n"
                    "    def choose_evict(self, tier, resident_keys):\n"
                    "        return min(resident_keys, key=lambda k: (self.freq.get(k, 0) * 8 + self.last.get(k, 0) * 0.01))\n"
                    "    def predict_prefetch(self, layer, active_experts, num_layers):\n"
                    "        if layer + 1 >= num_layers:\n"
                    "            return []\n"
                    "        scores = defaultdict(int)\n"
                    "        for e in active_experts:\n"
                    "            for nxt_e, cnt in self.co[(layer, e)].items():\n"
                    "                scores[nxt_e] += cnt\n"
                    "        top = sorted(scores.items(), key=lambda x: -x[1])[:6]\n"
                    "        return [(layer + 1, nxt_e) for nxt_e, _ in top]\n"
                    "    def should_compute_on_cpu(self, layer, expert_id):\n"
                    "        return self.freq.get((layer, expert_id), 0) <= 5\n"
                )
            return LLMResponse(f"```python\n{code}```\n", 140, 90, "mock-gpu-guided")

    return _GuidedMock()


def evolve_gpu_harness(
    *,
    report: GpuWeaknessReport,
    harness_dir: Path,
    proposer_llm: LLMClient,
    target: str = "prefetch",
    hardware: str = "laptop8",
    probe_iters: int = 3,
    dry_run: bool = False,
) -> tuple[HarnessConfig, ExperienceEntry]:
    """Run one Harness² Propose-Probe-Compose cycle driven by real-GPU telemetry."""
    from openquantum.inference_loop import InferenceDiscoveryLoop
    from openquantum.moe_sim import HardwareProfile

    h_dir = Path(harness_dir)
    active_path = h_dir / "gpu_active_harness.json"
    exp_lib = ExperienceLibrary(h_dir / "gpu_experience_library.json")
    active_cfg = (
        HarnessConfig.load(active_path) if active_path.exists() else HarnessConfig.default()
    )
    if not active_path.exists():
        active_cfg.save(active_path)

    profile = (
        HardwareProfile.desktop_8gb_32gb_nvme()
        if hardware == "desktop8"
        else HardwareProfile.laptop_8gb_16gb_nvme()
    )
    repo_root = Path(__file__).resolve().parent.parent
    baseline_map = {
        "allocator": repo_root / "challenges" / "inference" / "lamq_allocator_baseline.py",
        "prefetch": repo_root / "challenges" / "inference" / "magnitude_prefetch_baseline.py",
    }
    if target not in baseline_map:
        raise ValueError(f"Unsupported inference target {target!r}")
    baseline_path = baseline_map[target]
    probes_root = h_dir / "gpu_probes"

    def _run_probe(cfg: HarnessConfig, tag: str) -> float:
        client = (
            _harness_guided_dry_run_client(target, cfg)
            if dry_run
            else proposer_llm
        )
        summary = InferenceDiscoveryLoop(
            target=target,
            baseline_path=baseline_path,
            runs_dir=probes_root / tag,
            llm_client=client,
            profile=profile,
            max_iters=probe_iters,
            harness_config=cfg,
        ).run()
        return float(summary.best_score)

    base_score = _run_probe(active_cfg, f"baseline_v{active_cfg.version}")

    recent = exp_lib.render_recent()
    prompt_parts = [
        f"Target component: `{target}` on `{hardware}`",
        f"Active GPU harness version: v{active_cfg.version}",
        f"Current tactic_hints: {active_cfg.tactic_hints}",
        "",
        report.render_markdown(),
    ]
    if recent:
        prompt_parts.extend(["Recent GPU Harness² experiments:"] + [f"- {r}" for r in recent])

    prop_resp = proposer_llm.generate(GPU_HARNESS2_PROPOSER_PROMPT, "\n".join(prompt_parts))
    patch = _parse_json_patch(prop_resp.content)
    hypothesis = str(patch.get("hypothesis") or "Real-GPU telemetry mutation")
    candidate_cfg, summary_txt = apply_mutation_patch(active_cfg, patch)

    probe_score = _run_probe(candidate_cfg, f"gen_v{candidate_cfg.version}")
    adopted = probe_score > base_score
    if adopted:
        candidate_cfg.save(active_path)

    entry = ExperienceEntry(
        generation=len(exp_lib.entries) + 1,
        hypothesis=hypothesis,
        mutation_summary=summary_txt,
        baseline_score=round(base_score, 4),
        probe_score=round(probe_score, 4),
        baseline_cost=None,
        probe_cost=None,
        adopted=adopted,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    exp_lib.append(entry)
    return (candidate_cfg if adopted else active_cfg), entry
