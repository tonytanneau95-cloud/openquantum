"""Zero-dependency live web dashboard for openquantum runs, LemmaWiki, and OpenQASM 3."""

from __future__ import annotations

import json
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from openquantum.archive import RunArchive
from openquantum.leaderboard import load_results
from openquantum.qasm_export import export_lean_to_qasm


def build_dashboard_payload(
    runs_dir: Path,
    leaderboard_json: Path | None = None,
    harness_dir: Path | None = Path("harness"),
) -> dict[str, Any]:
    """Aggregate all discovery runs and optional leaderboard entries for the dashboard API."""
    runs_root = Path(runs_dir)
    runs: list[dict[str, Any]] = []
    best_global_cost: int | None = None
    total_verified = 0
    total_tokens = 0
    total_lemmas = 0

    if runs_root.exists():
        trace_files = sorted(runs_root.rglob("trace.jsonl"), reverse=True)
        for trace_file in trace_files:
            run_dir = trace_file.parent
            summary = RunArchive.summarize(run_dir)
            traces = [
                json.loads(line)
                for line in trace_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            wiki_file = run_dir / "lemma_wiki.json"
            lemma_count = 0
            if wiki_file.exists():
                wiki_raw = json.loads(wiki_file.read_text(encoding="utf-8"))
                lemma_count = len(wiki_raw.get("lemmas", []))

            challenge_module = str(traces[0].get("challenge_module") or "") if traces else ""
            model = str(traces[-1].get("model") or "") if traces else ""
            best_cost = summary.get("best_cost")
            verified_count = int(summary.get("verified_count") or 0)
            tokens = int(summary.get("total_prompt_tokens") or 0) + int(
                summary.get("total_completion_tokens") or 0
            )

            total_verified += verified_count
            total_tokens += tokens
            total_lemmas += lemma_count
            if isinstance(best_cost, int) and (
                best_global_cost is None or best_cost < best_global_cost
            ):
                best_global_cost = best_cost

            runs.append(
                {
                    "run_id": run_dir.name,
                    "challenge_module": challenge_module,
                    "model": model,
                    "iterations": int(summary.get("iterations") or 0),
                    "verified_count": verified_count,
                    "best_cost": best_cost,
                    "lemma_count": lemma_count,
                    "total_tokens": tokens,
                    "has_best_lean": (run_dir / "best.lean").exists(),
                }
            )

    leaderboard_rows: list[dict[str, Any]] = []
    if leaderboard_json and Path(leaderboard_json).exists():
        for row in load_results(Path(leaderboard_json)):
            leaderboard_rows.append(
                {
                    "challenge": row.challenge,
                    "model": row.model,
                    "cost": row.cost,
                    "verified_iters": row.verified_iters,
                    "total_iters": row.total_iters,
                    "date": row.date,
                    "source": row.source,
                }
            )

    harness_summary: dict[str, Any] | None = None
    if harness_dir is not None:
        h_path = Path(harness_dir)
        active_file = h_path / "active_harness.json"
        exp_file = h_path / "experience_library.json"
        if active_file.exists():
            active_raw = json.loads(active_file.read_text(encoding="utf-8"))
            exp_raw = (
                json.loads(exp_file.read_text(encoding="utf-8"))
                if exp_file.exists()
                else []
            )
            harness_summary = {
                "version": active_raw.get("version", 1),
                "tactic_hints": len(active_raw.get("tactic_hints") or []),
                "experiments": len(exp_raw),
                "adopted": sum(1 for item in exp_raw if item.get("adopted")),
            }

    return {
        "kpis": {
            "total_runs": len(runs),
            "total_verified": total_verified,
            "best_cost": best_global_cost,
            "total_lemmas": total_lemmas,
            "total_tokens": total_tokens,
        },
        "runs": runs,
        "leaderboard": leaderboard_rows,
        "harness": harness_summary,
    }


def build_run_detail(run_dir: Path) -> dict[str, Any]:
    """Return detailed traces, archive entries, LemmaWiki, and OpenQASM 3 preview for a run."""
    run_path = Path(run_dir)
    trace_file = run_path / "trace.jsonl"
    archive_file = run_path / "archive.json"
    wiki_file = run_path / "lemma_wiki.json"
    best_file = run_path / "best.lean"

    traces: list[dict[str, Any]] = []
    if trace_file.exists():
        for line in trace_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            code = str(item.get("candidate_code") or "")
            if len(code) > 4000:
                item["candidate_code"] = code[:4000] + "\n-- [truncated]"
            traces.append(item)

    archive = (
        json.loads(archive_file.read_text(encoding="utf-8"))
        if archive_file.exists()
        else []
    )
    wiki = (
        json.loads(wiki_file.read_text(encoding="utf-8"))
        if wiki_file.exists()
        else {"lemmas": [], "notes": []}
    )

    qasm_preview: dict[str, Any] | None = None
    best_lean = ""
    if best_file.exists():
        best_lean = best_file.read_text(encoding="utf-8")
        report = export_lean_to_qasm(best_lean, source_name="best.lean")
        qasm_preview = {
            "qasm_source": report.qasm_source,
            "num_qubits": report.num_qubits,
            "num_clbits": report.num_clbits,
            "t_count": report.t_count,
            "clifford_count": report.clifford_count,
            "measure_count": report.measure_count,
            "toff_count": report.toff_count,
            "cost_bound": report.cost_bound,
        }

    return {
        "run_id": run_path.name,
        "summary": RunArchive.summarize(run_path),
        "traces": traces,
        "archive": archive,
        "wiki": wiki,
        "best_lean": best_lean[:8000],
        "qasm_preview": qasm_preview,
    }


def render_dashboard_html() -> str:
    """Return a self-contained single-page HTML dashboard (zero external assets)."""
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>openquantum · Live Discovery Dashboard</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131a2e; --border: #232d4b;
    --text: #e6ecff; --muted: #8f9dc4; --accent: #5eead4;
    --ok: #34d399; --fail: #fb7185; --warn: #fbbf24;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
  .badge { font-size: 12px; color: var(--accent); border: 1px solid var(--accent); padding: 3px 10px; border-radius: 999px; }
  main { padding: 20px 24px; max-width: 1320px; margin: 0 auto; display: grid; gap: 18px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .kpi-label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi-val { font-size: 24px; font-weight: 700; margin-top: 6px; color: var(--accent); }
  .grid2 { display: grid; grid-template-columns: 320px 1fr; gap: 16px; }
  @media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } }
  .run-item { padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; margin-bottom: 8px; cursor: pointer; background: rgba(255,255,255,0.02); }
  .run-item.active { border-color: var(--accent); background: rgba(94,234,212,0.08); }
  .run-title { font-weight: 600; font-size: 13px; }
  .run-meta { font-size: 12px; color: var(--muted); margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  .ok { color: var(--ok); font-weight: 600; }
  .fail { color: var(--fail); font-weight: 600; }
  pre { background: #070b16; border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow: auto; font-size: 12px; line-height: 1.45; max-height: 300px; }
  h2 { font-size: 15px; margin: 0 0 12px 0; color: var(--text); }
  .split { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 900px) { .split { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>openquantum · Formal Quantum Discovery</h1>
  <span class="badge" id="statusBadge">Auto-refresh 4s</span>
</header>
<main>
  <section class="kpis" id="kpis"></section>
  <section class="grid2">
    <div class="card">
      <h2>Discovery Runs</h2>
      <div id="runsList">Loading...</div>
    </div>
    <div class="card">
      <h2>Cost Trajectory (Q·T / Verified Cost)</h2>
      <div id="chartBox"></div>
    </div>
  </section>
  <section class="card">
    <h2>Iteration Traces & Multi-Agent Notes</h2>
    <div id="tracesBox">Select a run to inspect iterations.</div>
  </section>
  <section class="split">
    <div class="card">
      <h2>Lemma Wiki</h2>
      <div id="wikiBox">No lemmas yet.</div>
    </div>
    <div class="card">
      <h2>OpenQASM 3.0 Preview (best.lean)</h2>
      <div id="qasmBox">No verified best.lean yet.</div>
    </div>
  </section>
</main>
<script>
let selectedRunId = null;

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}

function renderChart(traces) {
  const pts = traces.filter(t => t.ok && typeof t.cost === "number");
  if (!pts.length) return '<div style="color:#8f9dc4;font-size:13px;">No verified cost points yet.</div>';
  const w = 680, h = 190, pad = 34;
  const costs = pts.map(p => p.cost);
  const minC = Math.min(...costs), maxC = Math.max(...costs);
  const spanC = maxC === minC ? 1 : (maxC - minC);
  const maxIter = Math.max(...pts.map(p => p.iteration), 1);
  const coords = pts.map(p => {
    const x = pad + ((p.iteration - 1) / Math.max(maxIter - 1, 1)) * (w - pad * 2);
    const y = h - pad - ((p.cost - minC) / spanC) * (h - pad * 2);
    return {x, y, p};
  });
  const poly = coords.map(c => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const dots = coords.map(c =>
    `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="5" fill="#5eead4"><title>Iter ${c.p.iteration}: ${c.p.cost}</title></circle>
     <text x="${c.x.toFixed(1)}" y="${(c.y - 9).toFixed(1)}" fill="#e6ecff" font-size="11" text-anchor="middle">${c.p.cost}</text>`
  ).join("");
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:190px;background:#070b16;border-radius:8px;border:1px solid #232d4b;">
    <polyline fill="none" stroke="#5eead4" stroke-width="2.5" points="${poly}" />
    ${dots}
  </svg>`;
}

async function loadRun(runId) {
  selectedRunId = runId;
  const res = await fetch('/api/run/' + encodeURIComponent(runId));
  if (!res.ok) return;
  const d = await res.json();
  document.getElementById('chartBox').innerHTML = renderChart(d.traces || []);
  const rows = (d.traces || []).map(t => `
    <tr>
      <td>${t.iteration}</td>
      <td>${esc(t.mode)}</td>
      <td class="${t.ok ? 'ok' : 'fail'}">${t.ok ? 'VERIFIED' : esc(t.stage)}</td>
      <td>${t.cost !== null && t.cost !== undefined ? esc(t.cost) : '—'}</td>
      <td>${esc(t.model)}</td>
      <td style="font-size:12px;color:#8f9dc4;">${t.architect_plan ? esc(t.architect_plan.slice(0, 140)) : (t.raw_output ? esc(t.raw_output.slice(0, 140)) : '—')}</td>
    </tr>`).join('');
  document.getElementById('tracesBox').innerHTML = rows ? `<table><thead><tr><th>Iter</th><th>Mode</th><th>Status</th><th>Cost</th><th>Model</th><th>Plan / Diagnostic</th></tr></thead><tbody>${rows}</tbody></table>` : 'Empty trace.';
  const lemmas = (d.wiki && d.wiki.lemmas) || [];
  document.getElementById('wikiBox').innerHTML = lemmas.length
    ? lemmas.map(l => `<div style="margin-bottom:8px;font-size:12px;"><code>${esc(l.signature)}</code> <span style="color:#8f9dc4;">(iter ${l.source_iter}${l.cost !== null ? ', cost ' + l.cost : ''})</span></div>`).join('')
    : '<span style="color:#8f9dc4;font-size:13px;">No lemmas extracted yet.</span>';
  document.getElementById('qasmBox').innerHTML = d.qasm_preview
    ? `<pre>${esc(d.qasm_preview.qasm_source)}</pre>`
    : '<span style="color:#8f9dc4;font-size:13px;">No verified best.lean yet.</span>';
}

async function refresh() {
  const res = await fetch('/api/runs');
  const data = await res.json();
  const k = data.kpis || {};
  document.getElementById('kpis').innerHTML = [
    ['Runs', k.total_runs ?? 0],
    ['Verified Solutions', k.total_verified ?? 0],
    ['Best Global Cost', k.best_cost !== null && k.best_cost !== undefined ? k.best_cost : '—'],
    ['Wiki Lemmas', k.total_lemmas ?? 0],
    ['Total Tokens', k.total_tokens ?? 0],
  ].map(([lbl, val]) => `<div class="card"><div class="kpi-label">${lbl}</div><div class="kpi-val">${esc(val)}</div></div>`).join('');

  const runs = data.runs || [];
  if (!runs.length) {
    document.getElementById('runsList').innerHTML = '<div style="color:#8f9dc4;font-size:13px;">No runs found in directory.</div>';
    return;
  }
  if (!selectedRunId) selectedRunId = runs[0].run_id;
  document.getElementById('runsList').innerHTML = runs.map(r => `
    <div class="run-item ${r.run_id === selectedRunId ? 'active' : ''}" onclick="loadRun('${esc(r.run_id)}')">
      <div class="run-title">${esc(r.challenge_module || r.run_id)}</div>
      <div class="run-meta">${esc(r.run_id)} · ${r.verified_count}/${r.iterations} ok · best: ${r.best_cost ?? '—'}</div>
    </div>`).join('');
  await loadRun(selectedRunId);
}

refresh();
setInterval(refresh, 4000);
</script>
</body>
</html>
"""


def create_dashboard_server(
    runs_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    leaderboard_json: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer serving the dashboard UI and JSON APIs."""
    runs_root = Path(runs_dir).resolve()
    board_path = Path(leaderboard_json).resolve() if leaderboard_json else None

    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    render_dashboard_html().encode("utf-8"),
                )
                return

            if path == "/api/runs":
                payload = build_dashboard_payload(runs_root, board_path)
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/json; charset=utf-8",
                    json.dumps(payload).encode("utf-8"),
                )
                return

            if path.startswith("/api/run/"):
                raw_id = unquote(path[len("/api/run/") :])
                if not raw_id or "/" in raw_id or "\\" in raw_id or ".." in raw_id:
                    self._send_bytes(
                        HTTPStatus.BAD_REQUEST,
                        "application/json; charset=utf-8",
                        json.dumps({"error": "Invalid run_id"}).encode("utf-8"),
                    )
                    return
                candidate = (runs_root / raw_id).resolve()
                if candidate.parent != runs_root or not candidate.is_dir():
                    self._send_bytes(
                        HTTPStatus.NOT_FOUND,
                        "application/json; charset=utf-8",
                        json.dumps({"error": "Run not found"}).encode("utf-8"),
                    )
                    return
                detail = build_run_detail(candidate)
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/json; charset=utf-8",
                    json.dumps(detail).encode("utf-8"),
                )
                return

            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                "application/json; charset=utf-8",
                json.dumps({"error": "Not found"}).encode("utf-8"),
            )

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    return ThreadingHTTPServer((host, port), DashboardHandler)


def serve_dashboard(
    runs_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    leaderboard_json: Path | None = None,
    open_browser: bool = False,
) -> None:
    """Start the dashboard server and serve until interrupted."""
    server = create_dashboard_server(
        runs_dir,
        host=host,
        port=port,
        leaderboard_json=leaderboard_json,
    )
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"openquantum dashboard listening on {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.")
    finally:
        server.shutdown()
        server.server_close()
