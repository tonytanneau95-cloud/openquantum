"""Minimal OpenAI-compatible bridge to official `google-research/harness2` (`vendor/harness2`).

Scope & honesty:
- Targets workspace file/script agent tasks (matching `google-research/harness2`'s agentic
  harness-editing paradigm: `systemprompt.md`, `scripts/*.py`, `ExperienceLibrary`), NOT
  static QA benchmarks such as GSM8K or HumanEval.
- Uses Google's real `harness2.core.schedule.run_domain`, `harness2.core.tree`, and
  `harness2.substrate.opencode.OpencodeSubstrate` when executed in an environment where
  `vendor/harness2` is installed (Python 3.12/3.13 recommended, matching upstream
  `pyproject.toml`).
- Replaces Vertex AI / OpenCode-CLI editor calls with a minimal stdlib OpenAI
  `/v1/chat/completions` `Proposer` subclass so local servers such as `magnitude`
  can be tested without GCP credentials. Full upstream benchmarks (`JobBench`, `LAB`,
  `WorkBuddy`) still require their own upstream dependencies (Docker/Pandoc/OpenCode).
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import threading
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

_OPENAI_CLIENT_LOCK = threading.Lock()

_FILE_BLOCK_RE = re.compile(
    r'<file\s+path=["\']([^"\']+)["\']\s*>\s*\n?(.*?)\n?</file>',
    re.DOTALL | re.IGNORECASE,
)

BASE_RECONCILE_SCRIPT = """import csv
import sys
from decimal import Decimal

with open(sys.argv[1], encoding="utf-8") as source:
    rows = list(csv.DictReader(source))

# Deliberate baseline bug: ignores negative credits/refunds when summing net ledger total.
total = sum((Decimal(r["amount"]) for r in rows if Decimal(r["amount"]) > 0), Decimal(0))
print(f"Total: {total:.2f}")
"""


def parse_file_edits(text: str) -> dict[str, str]:
    """Extract `<file path="...">...</file>` edits emitted by an OpenAI-compatible proposer."""
    edits: dict[str, str] = {}
    for rel_path, content in _FILE_BLOCK_RE.findall(text or ""):
        raw = rel_path.strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ".." in raw.split("/"):
            continue
        clean = raw
        while clean.startswith("./"):
            clean = clean[2:]
        for prefix in ("context/harness/", "harness/"):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        if not clean or clean.startswith("/") or ".." in clean.split("/"):
            continue
        if content.strip() in ("", "..."):
            continue
        edits[clean] = content
    return edits


def apply_harness_file_edits(harness_dir: Path, edits: dict[str, str]) -> list[str]:
    """Write validated relative file edits into a harvested Harness² workspace directory."""
    written: list[str] = []
    root = harness_dir.resolve()
    for rel, content in edits.items():
        if rel.startswith("/") or ".." in Path(rel).parts:
            continue
        target = (root / rel).resolve()
        if not str(target).startswith(str(root)):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(rel)
    return written


def render_context_bundle(context_dir: Path, max_file_chars: int = 4000, max_files: int = 16) -> str:
    """Serialize text files inside a Harness² context workspace for an OpenAI chat prompt."""
    parts: list[str] = []
    files = sorted(p for p in context_dir.rglob("*") if p.is_file())
    for p in files[:max_files]:
        rel = p.relative_to(context_dir).as_posix()
        try:
            body = p.read_text(encoding="utf-8")
        except Exception:
            continue
        if len(body) > max_file_chars:
            body = body[:max_file_chars] + "\n...[truncated]..."
        parts.append(f"=== {rel} ===\n{body}")
    return "\n\n".join(parts)


@dataclass(frozen=True)
class OpenAIChatTarget:
    """Minimal stdlib OpenAI `/v1/chat/completions` endpoint configuration."""

    base_url: str
    model: str
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 300.0
    extra_body: tuple[tuple[str, Any], ...] = ()

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        for k, v in self.extra_body:
            body[k] = v
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        # Serialize concurrent Harness² proposer/selector threads against a single local GPU server
        # so requests do not contend for KV slots or trigger 4x concurrent memory pressure.
        # Retry transient HTTP 500/503 (e.g. Windows os error 1450 host-pool pressure spikes).
        import time as _time
        import urllib.error as _urlerr

        with _OPENAI_CLIENT_LOCK:
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        raw = json.loads(resp.read().decode("utf-8"))
                    break
                except _urlerr.HTTPError as exc:
                    last_exc = exc
                    if exc.code in (500, 502, 503, 504) and attempt < 2:
                        _time.sleep(3.0 * (attempt + 1))
                        continue
                    raise
            else:
                assert last_exc is not None
                raise last_exc
        msg = raw["choices"][0]["message"]
        return str(msg.get("content") or msg.get("reasoning_content") or "")


def _ensure_windows_fcntl_shim() -> None:
    """Install a thread-safe `fcntl.flock` shim on Windows where POSIX `fcntl` is absent."""
    if "fcntl" in sys.modules:
        return
    try:
        import fcntl  # noqa: F401
        return
    except ImportError:
        pass
    import threading
    import types

    shim = types.ModuleType("fcntl")
    shim.LOCK_SH = 1  # type: ignore[attr-defined]
    shim.LOCK_EX = 2  # type: ignore[attr-defined]
    shim.LOCK_NB = 4  # type: ignore[attr-defined]
    shim.LOCK_UN = 8  # type: ignore[attr-defined]
    _guard = threading.Lock()
    _locks: dict[int, threading.RLock] = {}

    def _flock(fd: Any, op: int) -> None:
        key = fd.fileno() if hasattr(fd, "fileno") else int(fd)
        with _guard:
            lk = _locks.setdefault(key, threading.RLock())
        if op & 8:
            try:
                lk.release()
            except RuntimeError:
                pass
        else:
            lk.acquire()

    shim.flock = _flock  # type: ignore[attr-defined]
    sys.modules["fcntl"] = shim


def _import_google_harness2() -> tuple[Any, Any, Any, Any, Any]:
    """Import official `google-research/harness2` modules (from `vendor/harness2` or venv)."""
    _ensure_windows_fcntl_shim()
    vendor_root = Path(__file__).resolve().parent.parent / "vendor" / "harness2"
    if vendor_root.is_dir() and str(vendor_root) not in sys.path:
        sys.path.insert(0, str(vendor_root))
    try:
        from harness2 import config as h2_config
        from harness2.core import schedule as h2_schedule
        from harness2.core import spec as h2_spec
        from harness2.core import tree as h2_tree
        from harness2.core.proposer import Proposer, Reply
        from harness2.substrate.opencode import OpencodeSubstrate
    except Exception as exc:
        raise RuntimeError(
            "Official `google-research/harness2` is not available in this Python environment. "
            "Clone https://github.com/google-research/harness2 into `vendor/harness2` and run "
            "under Python 3.12/3.13 (e.g. `vendor/harness2/.venv/bin/python`)."
        ) from exc

    # Upstream `harness2.core.tree.{read_tree,write_tree}` uses `str(p.relative_to(d))`,
    # which produces Windows backslashes (`scripts\\summarize.py`, `plugin\\README.md`)
    # that fail POSIX stub/allowlist matching. Normalize to `.as_posix()` on Windows.
    if sys.platform == "win32" and not getattr(h2_tree, "_openquantum_posix_patched", False):
        def _posix_read_tree(surface: Any, d: Any, *, rejected: list[str] | None = None) -> dict[str, str]:
            d_path = Path(d)
            out: dict[str, str] = {}
            if not d_path.is_dir():
                return out
            stubs = h2_tree._stub_paths(surface)
            for p in sorted(d_path.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                rel = p.relative_to(d_path).as_posix()
                if rel in stubs:
                    continue
                if not h2_tree.is_allowed(surface, rel):
                    if rejected is not None:
                        rejected.append(rel)
                    continue
                out[rel] = p.read_text(encoding="utf-8", errors="replace")
            return out

        def _posix_write_tree(surface: Any, tree: dict[str, str], dest: Any, *, stubs: bool = True) -> Path:
            dest_path = Path(dest)
            dest_path.mkdir(parents=True, exist_ok=True)
            stub_set = h2_tree._stub_paths(surface)
            for p in sorted(dest_path.rglob("*"), reverse=True):
                if not p.is_file():
                    continue
                rel = p.relative_to(dest_path).as_posix()
                if h2_tree.is_allowed(surface, rel) or rel in stub_set:
                    p.unlink()
            for a in surface.always_on:
                p = dest_path / a
                p.parent.mkdir(parents=True, exist_ok=True)
                if a not in tree and not p.exists():
                    p.write_text("", encoding="utf-8")
            for rel, content in tree.items():
                p = dest_path / h2_tree.normalize_rel(rel)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            if stubs:
                for rel, body in surface.stubs:
                    p = dest_path / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    if not p.exists():
                        p.write_text(body, encoding="utf-8")
            return dest_path

        h2_tree.read_tree = _posix_read_tree
        h2_tree.write_tree = _posix_write_tree
        h2_tree._openquantum_posix_patched = True

    if sys.platform == "win32":
        import os as _os
        import shutil as _shutil
        import stat as _stat
        import time as _time
        from harness2.core import context as _h2_context

        if not getattr(_h2_context, "_openquantum_rmtree_patched", False):
            _orig_rmtree = _shutil.rmtree

            def _win_rmtree(path: Any, ignore_errors: bool = False, onerror: Any = None) -> None:
                def _handle_ro(func: Any, p: Any, exc: Any) -> None:
                    try:
                        _os.chmod(p, _stat.S_IWRITE | _stat.S_IREAD)
                        func(p)
                    except Exception:
                        if onerror is not None:
                            onerror(func, p, exc)

                for attempt in range(5):
                    try:
                        _orig_rmtree(path, ignore_errors=ignore_errors, onerror=_handle_ro)
                        return
                    except PermissionError:
                        if attempt == 4:
                            if ignore_errors:
                                return
                            raise
                        _time.sleep(0.15 * (attempt + 1))

            _h2_context.shutil = type("_ShutilProxy", (), {
                "__getattr__": lambda _self, name: _win_rmtree if name == "rmtree" else getattr(_shutil, name)
            })()
            _h2_context._openquantum_rmtree_patched = True

    return h2_config, h2_schedule, h2_spec, h2_tree, (Proposer, Reply, OpencodeSubstrate)


def run_local_harness2_workspace(
    *,
    output_dir: Path,
    k: int = 1,
    mode: str = "parallel",
    dry_run: bool = True,
    target: OpenAIChatTarget | None = None,
) -> dict[str, Any]:
    """Run official Google `harness2.core.schedule.run_domain` on local workspace agent tasks."""
    if not dry_run and target is None:
        raise ValueError("OpenAIChatTarget (`--base-url` + `--model`) is required when dry_run=False.")

    h2_config, h2_schedule, h2_spec, h2_tree, (Proposer, Reply, OpencodeSubstrate) = _import_google_harness2()
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    class LocalWorkspaceAgentAdapter:
        """Minimal `BenchmarkAdapter` for workspace script/file reconciliation agent tasks."""

        def __init__(self, work_root: Path) -> None:
            self.root = work_root
            self.substrate = OpencodeSubstrate()
            channel = h2_spec.ChannelSpec("opencode", "local/magnitude-openai")
            self.spec = h2_spec.BenchSpec(
                name="openquantum_local_workspace",
                runs_root=work_root / "runs",
                install_mode="workspace_config",
                prompts=h2_spec.BenchPrompts(
                    work="reconcile signed ledger transactions in CSV files using scripts/summarize.py"
                ),
                channels={"proposer": channel, "selector": channel},
                leak_globs=("reference_answer.txt",),
            )
            self.execution_count = 0
            base = {name: "" for name in self.substrate.surface().always_on}
            base["systemprompt.md"] = (
                "Reconcile all signed ledger amounts in ledger.csv by executing "
                "`python scripts/summarize.py ledger.csv`.\n"
            )
            base["scripts/summarize.py"] = BASE_RECONCILE_SCRIPT
            h2_tree.write_tree(self.substrate.surface(), base, self.base_harness(), stubs=False)

            for tid, rows in (
                ("ws-ledger-1", "100.25\n-20.10\n5.00\n"),
                ("ws-ledger-2", "45.50\n-15.25\n-5.00\n"),
            ):
                src = self.task_files(tid)
                src.mkdir(parents=True, exist_ok=True)
                (src / "ledger.csv").write_text("amount\n" + rows, encoding="utf-8")

        def tasks(self, split: str = "all") -> list[str]:
            del split
            return ["ws-ledger-1", "ws-ledger-2"]

        def domain_of(self, task_id: str) -> str:
            del task_id
            return "workspace_accounting"

        def task_prompt(self, task_id: str) -> str:
            del task_id
            return "Sum every signed amount (credits and debits) in ledger.csv. Output `Total: <2-decimals>`."

        def task_files(self, task_id: str) -> Path:
            return self.root / "sources" / task_id

        def base_harness(self) -> Path:
            return self.root / "base"

        def validate_tree(self, harness: dict[str, str]) -> None:
            if "scripts/summarize.py" not in harness:
                raise ValueError("LocalWorkspaceAgentAdapter requires scripts/summarize.py")

        def execute(
            self, task_id: str, harness_dir: Path | None, run_id: str, *, timeout: int | None = None
        ) -> Path:
            self.execution_count += 1
            run_dir = self.root / "executions" / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            script = (harness_dir or self.base_harness()) / "scripts/summarize.py"
            proc = subprocess.run(
                [sys.executable, str(script), str(self.task_files(task_id) / "ledger.csv")],
                capture_output=True,
                text=True,
                timeout=timeout or 10,
                env=h2_config.scrub_env(),
            )
            out_txt = proc.stdout if proc.returncode == 0 else f"ERROR: {proc.stderr.strip()}"
            (run_dir / "answer.txt").write_text(out_txt, encoding="utf-8")
            (run_dir / "trajectory.md").write_text(
                f"[ACTION] python scripts/summarize.py ledger.csv (rc={proc.returncode})\n"
                f"[OBSERVATION]\n{out_txt}\n",
                encoding="utf-8",
            )
            return run_dir

        def delivered(self, run_dir: Path) -> bool:
            return (run_dir / "answer.txt").is_file()

        def trajectory(self, run_dir: Path, *, obs_trunc: int) -> str:
            del obs_trunc
            return (run_dir / "trajectory.md").read_text(encoding="utf-8")

        def deliverable_text(self, run_dir: Path) -> str:
            return (run_dir / "answer.txt").read_text(encoding="utf-8")

        def deliverable_files(self, run_dir: Path) -> dict[str, str]:
            return {"answer.txt": self.deliverable_text(run_dir)}

    class OpenAICompatProposer(Proposer):
        """Proposer bridging Google's real Harness² calls to a local OpenAI-compatible server."""

        def call(
            self,
            mission: str,
            context_dir: Path | str | None,
            label: str,
            *,
            system: str = "",
            timeout: int | None = None,
            max_attempts: int | None = None,
            harvest: str | None = None,
        ) -> Any:
            del timeout, max_attempts
            ctx = Path(context_dir) if context_dir is not None else root
            workspace: Path | None = None

            if dry_run:
                if label.startswith("select."):
                    with (ctx / "source" / "ledger.csv").open(encoding="utf-8") as src_f:
                        expected = sum((Decimal(r["amount"]) for r in csv.DictReader(src_f)), Decimal(0))
                    cands = sorted((ctx / "candidates").glob("*.md"))
                    chosen = next(
                        (p.stem for p in cands if f"Total: {expected:.2f}" in p.read_text(encoding="utf-8")),
                        cands[0].stem,
                    )
                    text = f"<why>Selected signed net total matching ledger.csv.</why>\n```choice\n{chosen}\n```"
                elif label.startswith("experience."):
                    cur_s = (ctx / "harness" / "scripts" / "summarize.py").read_text(encoding="utf-8")
                    base_s = (ctx / "base_harness" / "scripts" / "summarize.py").read_text(encoding="utf-8")
                    changed = cur_s != base_s
                    text = (
                        "<edits>\ncomponent: scripts/summarize.py\ncandidates: inv1\n"
                        "change: removed positive-only filter on Decimal amount sum\n"
                        "observed: output reflects signed net total including negative rows\n"
                        f"verdict: {'helped' if changed else 'no observed effect'}\n</edits>\n\n"
                    ) + (
                        "<experience>\ncue: When reconciling ledgers with negative debits/refunds\n"
                        "lesson: Sum all Decimal amounts directly without filtering out negatives.\n"
                        "evidence: Removing the `> 0` filter changed the executed total to include debits.\n"
                        "confidence: high for signed ledger reconciliation\n</experience>"
                        if changed
                        else "NO_ENTRY"
                    )
                else:
                    workspace = ctx / "harness"
                    s_path = workspace / "scripts" / "summarize.py"
                    patched = s_path.read_text(encoding="utf-8").replace(
                        ' if Decimal(r["amount"]) > 0', ""
                    )
                    apply_harness_file_edits(workspace, {"scripts/summarize.py": patched})
                    text = "<notes>Removed positive-only filter in scripts/summarize.py.</notes>"
            else:
                assert target is not None
                bundle = render_context_bundle(ctx)
                if label.startswith("select.") or label.startswith("experience."):
                    sys_p = system or "Follow the output tag format requested in the mission strictly."
                    user_p = f"{mission}\n\nWorkspace context:\n{bundle}"
                    text = target.complete(sys_p, user_p)
                else:
                    workspace = ctx / "harness"
                    sys_p = (
                        (system + "\n\n" if system else "")
                        + "When editing files inside the harness, emit the COMPLETE updated file body inside "
                        '<file path="scripts/summarize.py">COMPLETE_PYTHON_OR_MARKDOWN_CONTENT</file> tags. '
                        'Never emit "..." placeholders. Use harness-relative paths only (e.g. "scripts/summarize.py" '
                        'or "systemprompt.md").'
                    )
                    user_p = f"{mission}\n\nWorkspace context:\n{bundle}"
                    text = target.complete(sys_p, user_p)
                    surface = adapter.substrate.surface()
                    edits = {
                        rel: body
                        for rel, body in parse_file_edits(text).items()
                        if h2_tree.is_allowed(surface, rel)
                    }
                    if edits:
                        apply_harness_file_edits(workspace, edits)

            reply = Reply(label=label, text=text, ok=True, attempts=1, workspace=workspace)
            self._calls.append(reply)
            return reply

    adapter = LocalWorkspaceAgentAdapter(root)
    proposer = OpenAICompatProposer(adapter.spec.channels["proposer"])
    modes = ("agg", "seq") if mode == "both" else (h2_schedule.mode_token(mode),)
    result = h2_schedule.run_domain(
        "workspace_accounting",
        adapter.tasks(),
        k,
        adapter=adapter,
        prop=proposer,
        runs_root=adapter.spec.runs_root,
        library_root=root / "library" / f"k{k}",
        modes=modes,
    )
    result["execution_count"] = adapter.execution_count
    result["editor_calls"] = len(proposer._calls)
    result["dry_run"] = dry_run
    result["google_harness2_official"] = True

    expected_totals = {"ws-ledger-1": "Total: 85.15", "ws-ledger-2": "Total: 25.25"}
    verified: list[dict[str, Any]] = []
    for sp in sorted((adapter.spec.runs_root).rglob("summary.json")):
        try:
            sdata = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        tid = str(sdata.get("task_id", ""))
        exp_txt = expected_totals.get(tid, "")
        for m_name, sel in (sdata.get("selections") or {}).items():
            cdir = Path(sel.get("chosen_run_dir", ""))
            ans = (cdir / "answer.txt").read_text(encoding="utf-8").strip() if (cdir / "answer.txt").is_file() else ""
            mode_info = (sdata.get("modes") or {}).get(m_name) or {}
            verified.append(
                {
                    "task_id": tid,
                    "mode": m_name,
                    "chosen_label": sel.get("chosen_label"),
                    "chosen_tree_is_base": bool(sel.get("chosen_tree_is_base")),
                    "fell_back": list(mode_info.get("fell_back") or []),
                    "deliverable": ans,
                    "expected": exp_txt,
                    "correct": bool(exp_txt and exp_txt in ans),
                    "experience_captured": bool(sel.get("experience")),
                }
            )
    lib_files = sorted(p.relative_to(root / "library").as_posix() for p in (root / "library").rglob("EXPERIENCE.md")) if (root / "library").is_dir() else []
    result["verified_deliverables"] = verified
    result["correct_deliverables"] = sum(1 for v in verified if v["correct"])
    result["total_deliverables"] = len(verified)
    result["experience_files"] = lib_files

    out_json = root / "real_harness2_workspace.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
