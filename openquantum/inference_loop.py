"""Multi-agent + Harness² optimization loop for laptop MoE inference (`lookatmyquant` & `magnitude`)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from openquantum.bench_verifier import BenchmarkVerifier
from openquantum.llm import LLMClient, LLMResponse
from openquantum.moe_sim import BenchMetrics, HardwareProfile, Qwen4MoEModelSpec

if TYPE_CHECKING:
    from openquantum.harness2 import HarnessConfig

INFERENCE_SYSTEM_PROMPT = """You are an expert LLM inference systems & quantization engineer optimizing Qwen4-35B-A3B for a laptop with 8 GB VRAM (7.2 GB usable), 16 GB RAM (9.2 GB usable), and 500 GB NVMe SSD.

Strict rules:
1. Never import `os`, `subprocess`, `socket`, `shutil`, `urllib`, `http`, `sys`, `ctypes`, `multiprocessing`, or `pathlib`.
2. Preserve the exact required Python function/class interface from the baseline.
3. Respect strict laptop memory budgets (VRAM <= 7.2 GB, RAM <= 9.2 GB).
4. Output ONLY one complete Python file inside a single ```python ... ``` fenced code block.
"""

_PY_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    """Extract the largest fenced Python code block from an LLM response."""
    py_matches = [m.strip() for m in _PY_BLOCK_RE.findall(text) if m.strip()]
    if py_matches:
        return max(py_matches, key=len) + "\n"
    any_matches = [m.strip() for m in _ANY_BLOCK_RE.findall(text) if m.strip()]
    if any_matches:
        return max(any_matches, key=len) + "\n"
    raise ValueError("No fenced ```python ... ``` code block found in LLM response.")


class MockInferenceLLMClient:
    """Deterministic multi-role mock client for `--dry-run` laptop inference optimization."""

    def __init__(self, target: str) -> None:
        self.target = target
        self.prover_calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del user_prompt
        if "Critic" in system_prompt:
            return LLMResponse(
                content=(
                    "- Bottleneck: cold MoE experts hit NVMe/PCIe stalls.\n"
                    "- Maximize hot VRAM packing + co-activation prefetching + CPU cold compute."
                ),
                prompt_tokens=70,
                completion_tokens=30,
                model="mock-inference-critic",
            )
        if "Architect" in system_prompt:
            return LLMResponse(
                content=(
                    "1. Fill ~7.1 GB VRAM with hot experts + 3-bit MTP + 8-bit KV.\n"
                    "2. Fill ~9.0 GB pinned RAM with warm experts + enable CPU cold compute.\n"
                    "3. Prefetch L->L+1 co-activated experts asynchronously."
                ),
                prompt_tokens=90,
                completion_tokens=40,
                model="mock-inference-architect",
            )

        self.prover_calls += 1
        if self.target == "allocator":
            return self._mock_allocator_step()
        return self._mock_prefetch_step()

    def _mock_allocator_step(self) -> LLMResponse:
        if self.prover_calls == 1:
            # Deliberately exceed VRAM budget to exercise repair loop.
            code = (
                "def build_plan(profile_dict, model_dict):\n"
                "    return {\n"
                "        'hot_fraction': 0.92, 'warm_fraction': 0.08,\n"
                "        'hot_bpw': 4.0, 'warm_bpw': 3.0, 'cold_bpw': 2.0,\n"
                "        'use_mtp': True, 'use_cpu_cold_compute': False, 'kv_8bit': True,\n"
                "    }\n"
            )
            return LLMResponse(f"```python\n{code}```\n", 140, 70, "mock-inference-llm")
        if self.prover_calls == 2:
            code = (
                "def build_plan(profile_dict, model_dict):\n"
                "    return {\n"
                "        'hot_fraction': 0.42, 'warm_fraction': 0.53,\n"
                "        'hot_bpw': 3.5, 'warm_bpw': 3.0, 'cold_bpw': 2.5,\n"
                "        'use_mtp': True, 'use_cpu_cold_compute': False, 'kv_8bit': True,\n"
                "    }\n"
            )
            return LLMResponse(f"```python\n{code}```\n", 180, 80, "mock-inference-llm")

        code = (
            "def build_plan(profile_dict, model_dict):\n"
            "    return {\n"
            "        'hot_fraction': 0.37, 'warm_fraction': 0.63,\n"
            "        'hot_bpw': 4.0, 'warm_bpw': 2.85, 'cold_bpw': 2.5,\n"
            "        'use_mtp': True, 'use_cpu_cold_compute': True, 'kv_8bit': True,\n"
            "    }\n"
        )
        return LLMResponse(f"```python\n{code}```\n", 200, 85, "mock-inference-llm")

    def _mock_prefetch_step(self) -> LLMResponse:
        if self.prover_calls == 1:
            code = "class MoECachePolicy:\n    def broken(self):\n        return UNDEFINED_VAR\n"
            return LLMResponse(f"```python\n{code}```\n", 140, 60, "mock-inference-llm")
        if self.prover_calls == 2:
            code = (
                "from collections import defaultdict\n\n"
                "class MoECachePolicy:\n"
                "    def __init__(self):\n"
                "        self.freq = defaultdict(int)\n"
                "        self.last = {}\n"
                "        self.co = defaultdict(lambda: defaultdict(int))\n"
                "        self.prev_layer_experts = {}\n\n"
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
                "            del cur[:-8]\n\n"
                "    def choose_evict(self, tier, resident_keys):\n"
                "        return min(resident_keys, key=lambda k: (self.freq.get(k, 0), self.last.get(k, 0)))\n\n"
                "    def predict_prefetch(self, layer, active_experts, num_layers):\n"
                "        if layer + 1 >= num_layers:\n"
                "            return []\n"
                "        scores = defaultdict(int)\n"
                "        for e in active_experts:\n"
                "            for nxt_e, cnt in self.co[(layer, e)].items():\n"
                "                scores[nxt_e] += cnt\n"
                "        top = sorted(scores.items(), key=lambda x: -x[1])[:4]\n"
                "        return [(layer + 1, nxt_e) for nxt_e, _ in top]\n\n"
                "    def should_compute_on_cpu(self, layer, expert_id):\n"
                "        return False\n"
            )
            return LLMResponse(f"```python\n{code}```\n", 220, 140, "mock-inference-llm")

        code = (
            "from collections import defaultdict\n\n"
            "class MoECachePolicy:\n"
            "    def __init__(self):\n"
            "        self.freq = defaultdict(int)\n"
            "        self.last = {}\n"
            "        self.co = defaultdict(lambda: defaultdict(int))\n"
            "        self.prev_layer_experts = {}\n\n"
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
            "            del cur[:-8]\n\n"
            "    def choose_evict(self, tier, resident_keys):\n"
            "        return min(resident_keys, key=lambda k: (self.freq.get(k, 0) * 4 + self.last.get(k, 0) * 0.01))\n\n"
            "    def predict_prefetch(self, layer, active_experts, num_layers):\n"
            "        if layer + 1 >= num_layers:\n"
            "            return []\n"
            "        scores = defaultdict(int)\n"
            "        for e in active_experts:\n"
            "            for nxt_e, cnt in self.co[(layer, e)].items():\n"
            "                scores[nxt_e] += cnt\n"
            "        top = sorted(scores.items(), key=lambda x: -x[1])[:6]\n"
            "        return [(layer + 1, nxt_e) for nxt_e, _ in top]\n\n"
            "    def should_compute_on_cpu(self, layer, expert_id):\n"
            "        return self.freq.get((layer, expert_id), 0) <= 3\n"
        )
        return LLMResponse(f"```python\n{code}```\n", 240, 155, "mock-inference-llm")


@dataclass(frozen=True)
class InferenceSummary:
    """Summary returned after an `InferenceDiscoveryLoop` finishes."""

    run_dir: Path
    target: str
    iterations: int
    verified_count: int
    baseline_tok_s: float
    baseline_score: float
    best_tok_s: float
    best_score: float
    total_prompt_tokens: int
    total_completion_tokens: int


class InferenceDiscoveryLoop:
    """Runs Critic -> Architect -> Prover + `BenchmarkVerifier` for laptop MoE inference."""

    def __init__(
        self,
        *,
        target: str,
        baseline_path: Path,
        runs_dir: Path,
        llm_client: LLMClient,
        profile: HardwareProfile | None = None,
        model_spec: Qwen4MoEModelSpec | None = None,
        trace_path: Path | None = None,
        max_iters: int = 4,
        harness_config: HarnessConfig | None = None,
    ) -> None:
        self.target = target
        self.baseline_path = Path(baseline_path)
        self.profile = profile or HardwareProfile.laptop_8gb_16gb_nvme()
        self.model_spec = model_spec or Qwen4MoEModelSpec()
        self.llm = llm_client
        self.max_iters = max(1, max_iters)
        self.harness_config = harness_config
        self.verifier = BenchmarkVerifier(
            target=target,
            profile=self.profile,
            model_spec=self.model_spec,
            trace_path=trace_path,
        )

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_{target}"
        self.run_dir = Path(runs_dir) / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.run_dir / "trace.jsonl"
        self.best_file = self.run_dir / "best.py"

    def _record_trace(self, row: dict[str, object]) -> None:
        with self.trace_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def run(self) -> InferenceSummary:
        baseline_code = self.baseline_path.read_text(encoding="utf-8")
        base_metrics, _ = self.verifier.verify(baseline_code)
        if not base_metrics.ok:
            raise RuntimeError(f"Baseline {self.baseline_path} failed: {base_metrics.error}")

        best_code = baseline_code
        best_metrics = base_metrics
        self.best_file.write_text(best_code, encoding="utf-8")

        last_code: str | None = None
        last_metrics: BenchMetrics | None = None
        verified_count = 0
        total_prompt = 0
        total_completion = 0

        print(
            f"Baseline [{self.target} on {self.profile.name}]: "
            f"score={base_metrics.score} tok/s={base_metrics.tok_s} "
            f"VRAM={base_metrics.vram_gb}GB RAM={base_metrics.ram_gb}GB"
        )

        for iteration in range(1, self.max_iters + 1):
            if last_metrics is not None and not last_metrics.ok and last_code is not None:
                mode = "repair"
                user_prompt = (
                    f"Target `{self.target}` failed verification: {last_metrics.error}\n\n"
                    f"Previous code:\n```python\n{last_code}\n```\n"
                    "Fix the issue while staying within 7.2 GB VRAM and 9.2 GB RAM."
                )
                critic_note = None
                arch_note = None
            else:
                mode = "optimize"
                critic_resp = self.llm.generate(
                    "You are the Inference Critic.",
                    f"Current best score={best_metrics.score}, tok/s={best_metrics.tok_s}, "
                    f"VRAM={best_metrics.vram_gb}GB, RAM={best_metrics.ram_gb}GB.\n{best_code}",
                )
                critic_note = critic_resp.content.strip()
                total_prompt += critic_resp.prompt_tokens
                total_completion += critic_resp.completion_tokens

                arch_extra = ""
                if self.harness_config and self.harness_config.architect_guidelines:
                    arch_extra = "\nHarness² Guidelines:\n" + "\n".join(
                        f"- {g}" for g in self.harness_config.architect_guidelines
                    )

                arch_resp = self.llm.generate(
                    "You are the Inference Architect.",
                    f"Target: {self.target} on {self.profile.name}.\n"
                    f"Critic notes:\n{critic_note}{arch_extra}\nCurrent best code:\n```python\n{best_code}\n```",
                )
                arch_note = arch_resp.content.strip()
                total_prompt += arch_resp.prompt_tokens
                total_completion += arch_resp.completion_tokens

                user_prompt = (
                    f"Optimize `{self.target}` for {self.model_spec.name} on {self.profile.name} "
                    f"(VRAM <= {self.profile.vram_budget_gb} GB, RAM <= {self.profile.ram_budget_gb} GB).\n"
                    f"Current best score={best_metrics.score}, tok/s={best_metrics.tok_s}.\n"
                    f"Architect plan:\n{arch_note}\n\n"
                    f"Current best code:\n```python\n{best_code}\n```"
                )

            sys_prompt = (
                self.harness_config.render_system_prompt(INFERENCE_SYSTEM_PROMPT)
                if self.harness_config is not None
                else INFERENCE_SYSTEM_PROMPT
            )
            resp = self.llm.generate(sys_prompt, user_prompt)
            total_prompt += resp.prompt_tokens
            total_completion += resp.completion_tokens

            try:
                cand_code = extract_python_code(resp.content)
            except ValueError as exc:
                last_metrics = BenchMetrics(
                    ok=False,
                    target=self.target,
                    score=0.0,
                    tok_s=0.0,
                    vram_gb=0.0,
                    ram_gb=0.0,
                    ssd_gb=0.0,
                    error=str(exc),
                )
                self._record_trace(
                    {
                        "challenge_module": f"Inference.{self.target}",
                        "iteration": iteration,
                        "mode": mode,
                        "ok": False,
                        "stage": "extract_error",
                        "cost": None,
                        "model": resp.model,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "raw_output": str(exc),
                    }
                )
                print(f"[iter {iteration}/{self.max_iters}] mode={mode} FAIL (extract_error)")
                continue

            metrics, dur = self.verifier.verify(cand_code)
            last_code = cand_code
            last_metrics = metrics

            is_new_best = False
            if metrics.ok:
                verified_count += 1
                if metrics.score > best_metrics.score:
                    best_metrics = metrics
                    best_code = cand_code
                    self.best_file.write_text(cand_code, encoding="utf-8")
                    is_new_best = True

            self._record_trace(
                {
                    "challenge_module": f"Inference.{self.target}",
                    "iteration": iteration,
                    "mode": mode,
                    "ok": metrics.ok,
                    "stage": "verified" if metrics.ok else "benchmark_fail",
                    "score": metrics.score,
                    "tok_s": metrics.tok_s,
                    "vram_gb": metrics.vram_gb,
                    "ram_gb": metrics.ram_gb,
                    "cost": int(round(1_000_000 / max(metrics.score, 0.1))) if metrics.ok else None,
                    "is_new_best": is_new_best,
                    "duration_s": round(dur, 3),
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "model": resp.model,
                    "architect_plan": arch_note,
                    "critic_report": critic_note,
                    "candidate_code": cand_code,
                    "metrics": asdict(metrics),
                    "raw_output": metrics.error if not metrics.ok else "",
                }
            )

            status = "OK" if metrics.ok else "FAIL"
            best_lbl = " [NEW BEST]" if is_new_best else ""
            if metrics.ok:
                print(
                    f"[iter {iteration}/{self.max_iters}] mode={mode} {status} "
                    f"score={metrics.score} tok/s={metrics.tok_s} "
                    f"VRAM={metrics.vram_gb}GB RAM={metrics.ram_gb}GB{best_lbl}"
                )
            else:
                print(f"[iter {iteration}/{self.max_iters}] mode={mode} FAIL ({metrics.error})")

        return InferenceSummary(
            run_dir=self.run_dir,
            target=self.target,
            iterations=self.max_iters,
            verified_count=verified_count,
            baseline_tok_s=base_metrics.tok_s,
            baseline_score=base_metrics.score,
            best_tok_s=best_metrics.tok_s,
            best_score=best_metrics.score,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
        )
