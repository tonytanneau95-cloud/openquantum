"""Tests for LemmaWiki, multi-agent roles, and evolutionary DiscoveryLoop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from openquantum.agents import AgentTeam
from openquantum.config import ChallengeConfig, RunConfig
from openquantum.lean_verifier import MockLeanVerifier
from openquantum.llm import MockLLMClient
from openquantum.loop import DiscoveryLoop
from openquantum.wiki import LemmaWiki, extract_lean_declarations

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWikiAndAgents(unittest.TestCase):
    def test_extract_declarations_and_wiki_dedup(self) -> None:
        code_v1 = """
        -- theorem ignored : True := trivial
        def helperAncilla : ℕ := 16
        theorem main_correctness : True := trivial
        """
        code_v2 = """
        def helperAncilla : ℕ := 12
        theorem main_correctness : True := trivial
        lemma fast_uncompute : True := trivial
        """
        decls = extract_lean_declarations(code_v2)
        names = [name for _, name, _ in decls]
        self.assertEqual(names, ["helperAncilla", "main_correctness", "fast_uncompute"])

        with tempfile.TemporaryDirectory() as tmpdir:
            wiki_path = Path(tmpdir) / "lemma_wiki.json"
            wiki = LemmaWiki(wiki_path)
            added1 = wiki.ingest_verified(1, code_v1, cost=500, note="Initial baseline")
            self.assertEqual(added1, 2)

            # Strictly lower cost updates existing entries and adds fast_uncompute.
            added2 = wiki.ingest_verified(2, code_v2, cost=320, note="Uncompute early")
            self.assertEqual(added2, 3)

            # Higher cost should NOT overwrite better cost.
            added3 = wiki.ingest_verified(3, code_v1, cost=900)
            self.assertEqual(added3, 0)

            reloaded = LemmaWiki(wiki_path)
            self.assertEqual(reloaded.lemmas["helperAncilla"].cost, 320)
            rendered = reloaded.render_for_prompt()
            self.assertTrue(any("fast_uncompute" in line for line in rendered))
            self.assertTrue(any("Uncompute early" in line for line in rendered))

    def test_multi_agent_loop_improves_over_four_iters(self) -> None:
        challenge_path = REPO_ROOT / "examples" / "arcsin_k25.json"
        challenge = ChallengeConfig.from_json(challenge_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            client = MockLLMClient(cost_def_short="arcsinK25ConstCost")
            run_cfg = RunConfig(
                fqc_dir=tmp_path / "nonexistent_fqc",
                challenge_path=challenge_path,
                runs_dir=tmp_path / "runs",
                max_iters=4,
                dry_run=True,
            )
            loop = DiscoveryLoop(
                challenge=challenge,
                run_config=run_cfg,
                llm_client=client,
                verifier=MockLeanVerifier(),
                agent_team=AgentTeam.from_single_client(client),
                enable_multi_agent=True,
            )
            summary = loop.run()

            self.assertEqual(summary.iterations, 4)
            self.assertEqual(summary.verified_count, 3)
            self.assertEqual(summary.best_cost, 310000)

            wiki_file = summary.run_dir / "lemma_wiki.json"
            self.assertTrue(wiki_file.exists())
            wiki_data = json.loads(wiki_file.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(wiki_data["lemmas"]), 4)

            traces = [
                json.loads(line)
                for line in (summary.run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            # Iterations 3 and 4 run in optimize mode with Critic + Architect active.
            self.assertIsNotNone(traces[2]["architect_plan"])
            self.assertIsNotNone(traces[2]["critic_report"])
            self.assertEqual(traces[3]["cost"], 310000)


if __name__ == "__main__":
    unittest.main()
