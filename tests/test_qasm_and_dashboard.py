"""Tests for Stage 5: OpenQASM 3.0 exporter and live web dashboard."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from openquantum.config import ChallengeConfig, RunConfig
from openquantum.dashboard import (
    build_dashboard_payload,
    build_run_detail,
    create_dashboard_server,
)
from openquantum.lean_verifier import MockLeanVerifier
from openquantum.llm import MockLLMClient
from openquantum.loop import DiscoveryLoop
from openquantum.qasm_export import export_lean_to_qasm

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestQasmAndDashboard(unittest.TestCase):
    def test_export_lean_to_qasm_extracts_gates_and_cost(self) -> None:
        sample_lean = """
        -- PrimitiveGate.T 99 (ignored comment)
        def sbox4ConstCost : ℕ := 1280
        def myCirc (rData : QRegister 4 n) :=
          [
            PrimitiveGate.H 0,
            PrimitiveGate.CX 0 1,
            PrimitiveGate.T 1,
            PrimitiveGate.Tdg 2,
            measure 1,
            reset 2
          ]
        """
        report = export_lean_to_qasm(sample_lean, source_name="sample.lean")
        self.assertIn("OPENQASM 3.0;", report.qasm_source)
        self.assertIn('include "stdgates.inc";', report.qasm_source)
        self.assertEqual(report.num_qubits, 4)
        self.assertEqual(report.num_clbits, 1)
        self.assertEqual(report.t_count, 2)
        self.assertEqual(report.clifford_count, 2)
        self.assertEqual(report.measure_count, 1)
        self.assertEqual(report.toff_count, 0)
        self.assertEqual(report.cost_bound, 1280)
        self.assertIn("h q[0];", report.qasm_source)
        self.assertIn("cx q[0], q[1];", report.qasm_source)
        self.assertIn("t q[1];", report.qasm_source)
        self.assertIn("tdg q[2];", report.qasm_source)
        self.assertIn("c[0] = measure q[1];", report.qasm_source)
        self.assertIn("reset q[2];", report.qasm_source)

    def test_dashboard_payload_detail_and_http_server(self) -> None:
        challenge_path = REPO_ROOT / "challenges" / "crypto" / "MiniSBox4ConstCost.json"
        challenge = ChallengeConfig.from_json(challenge_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            runs_dir = tmp_path / "runs"
            run_cfg = RunConfig(
                fqc_dir=tmp_path / "no_fqc",
                challenge_path=challenge_path,
                runs_dir=runs_dir,
                max_iters=4,
                dry_run=True,
            )
            summary = DiscoveryLoop(
                challenge=challenge,
                run_config=run_cfg,
                llm_client=MockLLMClient(cost_def_short="sbox4ConstCost"),
                verifier=MockLeanVerifier(),
                enable_multi_agent=True,
            ).run()

            payload = build_dashboard_payload(
                runs_dir, REPO_ROOT / "leaderboard" / "results.json"
            )
            self.assertEqual(payload["kpis"]["total_runs"], 1)
            self.assertEqual(payload["kpis"]["total_verified"], 3)
            self.assertEqual(payload["kpis"]["best_cost"], 310000)
            self.assertGreaterEqual(len(payload["leaderboard"]), 4)

            detail = build_run_detail(summary.run_dir)
            self.assertEqual(len(detail["traces"]), 4)
            self.assertIsNotNone(detail["qasm_preview"])
            self.assertIn("OPENQASM 3.0;", detail["qasm_preview"]["qasm_source"])

            server = create_dashboard_server(
                runs_dir,
                host="127.0.0.1",
                port=0,
                leaderboard_json=REPO_ROOT / "leaderboard" / "results.json",
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn("openquantum", html)

                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/runs", timeout=5
                ) as resp:
                    api_runs = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(api_runs["kpis"]["best_cost"], 310000)

                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/run/{summary.run_dir.name}", timeout=5
                ) as resp:
                    api_detail = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(api_detail["run_id"], summary.run_dir.name)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/api/run/..%2Fetc", timeout=5
                    )
                self.assertIn(ctx.exception.code, (400, 404))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
