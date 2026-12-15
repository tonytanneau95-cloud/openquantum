"""Sandboxed benchmark verifier for `lookatmyquant` and `magnitude` optimization runs."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from openquantum.moe_sim import BenchMetrics, HardwareProfile, Qwen4MoEModelSpec

_FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "shutil",
        "urllib",
        "http",
        "sys",
        "ctypes",
        "multiprocessing",
        "pathlib",
    }
)


def find_forbidden_python_imports(code: str) -> list[str]:
    """Inspect Python AST and return any forbidden stdlib imports."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_IMPORTS and root not in found:
                    found.append(root)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in _FORBIDDEN_IMPORTS and root not in found:
                found.append(root)
    return found


class BenchmarkVerifier:
    """Executes candidate Python policies/allocators inside a constrained subprocess."""

    def __init__(
        self,
        *,
        target: str,
        profile: HardwareProfile | None = None,
        model_spec: Qwen4MoEModelSpec | None = None,
        trace_path: Path | None = None,
        timeout_s: int = 15,
    ) -> None:
        if target not in ("allocator", "prefetch"):
            raise ValueError(f"Unsupported inference benchmark target: {target!r}")
        self.target = target
        self.profile = profile or HardwareProfile.laptop_8gb_16gb_nvme()
        self.model_spec = model_spec or Qwen4MoEModelSpec()
        self.trace_path = Path(trace_path) if trace_path else None
        self.timeout_s = timeout_s
        self.repo_root = Path(__file__).resolve().parent.parent

    def verify(self, candidate_code: str) -> tuple[BenchMetrics, float]:
        t0 = time.monotonic()

        try:
            ast.parse(candidate_code)
        except SyntaxError as exc:
            return (
                BenchMetrics(
                    ok=False,
                    target=self.target,
                    score=0.0,
                    tok_s=0.0,
                    vram_gb=0.0,
                    ram_gb=0.0,
                    ssd_gb=0.0,
                    error=f"SyntaxError at line {exc.lineno}: {exc.msg}",
                ),
                time.monotonic() - t0,
            )

        forbidden = find_forbidden_python_imports(candidate_code)
        if forbidden:
            return (
                BenchMetrics(
                    ok=False,
                    target=self.target,
                    score=0.0,
                    tok_s=0.0,
                    vram_gb=0.0,
                    ram_gb=0.0,
                    ssd_gb=0.0,
                    error=f"Forbidden imports in candidate code: {', '.join(forbidden)}",
                ),
                time.monotonic() - t0,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            cand_file = Path(tmpdir) / "candidate.py"
            cand_file.write_text(candidate_code, encoding="utf-8")

            runner = (
                "import importlib.util, json, sys\n"
                f"sys.path.insert(0, {json.dumps(str(self.repo_root))})\n"
                "from dataclasses import asdict\n"
                "from pathlib import Path\n"
                "from openquantum.moe_sim import (\n"
                "    HardwareProfile, Qwen4MoEModelSpec, evaluate_allocator_plan,\n"
                "    evaluate_cache_policy, load_moe_trace\n"
                ")\n"
                f"spec = importlib.util.spec_from_file_location('cand', {json.dumps(str(cand_file))})\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                f"profile = HardwareProfile(**{json.dumps(asdict(self.profile))})\n"
                f"model = Qwen4MoEModelSpec(**{json.dumps(asdict(self.model_spec))})\n"
                f"if {json.dumps(self.target)} == 'allocator':\n"
                "    plan = mod.build_plan(asdict(profile), asdict(model))\n"
                "    metrics = evaluate_allocator_plan(plan, profile, model)\n"
                "else:\n"
                "    policy = mod.MoECachePolicy()\n"
                f"    tp = {repr(str(self.trace_path) if self.trace_path else None)}\n"
                "    trace = load_moe_trace(Path(tp)) if tp else None\n"
                "    metrics = evaluate_cache_policy(policy, profile, model, trace=trace)\n"
                "print(json.dumps(metrics.to_dict()))\n"
            )
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", runner],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return (
                    BenchMetrics(
                        ok=False,
                        target=self.target,
                        score=0.0,
                        tok_s=0.0,
                        vram_gb=0.0,
                        ram_gb=0.0,
                        ssd_gb=0.0,
                        error=f"Candidate timed out after {self.timeout_s}s.",
                    ),
                    time.monotonic() - t0,
                )

            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()[-1200:]
                return (
                    BenchMetrics(
                        ok=False,
                        target=self.target,
                        score=0.0,
                        tok_s=0.0,
                        vram_gb=0.0,
                        ram_gb=0.0,
                        ssd_gb=0.0,
                        error=f"Runtime error: {err}",
                    ),
                    time.monotonic() - t0,
                )

            raw_json = proc.stdout.strip().splitlines()[-1]
            data = json.loads(raw_json)
            return BenchMetrics(**data), time.monotonic() - t0
