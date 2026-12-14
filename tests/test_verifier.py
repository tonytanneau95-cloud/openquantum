"""Tests for static Lean checks, comment stripping, diagnostics, and cost extraction."""

from __future__ import annotations

import unittest

from openquantum.lean_verifier import (
    extract_nat_constant,
    find_forbidden_tokens,
    parse_lean_diagnostics,
    strip_lean_comments_and_strings,
)


class TestVerifierHelpers(unittest.TestCase):
    def test_ignores_forbidden_tokens_in_comments_and_strings(self) -> None:
        code = """
        -- Do not use sorry or admit here!
        /-
          Nested /- sorry -/ block comment with axiom foo : Prop
        -/
        def msg : String := "never write sorry"
        def okVal : ℕ := 123
        """
        stripped = strip_lean_comments_and_strings(code)
        self.assertNotIn("sorry", stripped)
        self.assertNotIn("admit", stripped)
        self.assertNotIn("axiom", stripped)
        self.assertEqual(find_forbidden_tokens(code), [])

    def test_detects_real_forbidden_tokens(self) -> None:
        code = """
        axiom cheat : True
        theorem t : True := by sorry
        """
        found = find_forbidden_tokens(code)
        self.assertEqual(found, ["sorry", "axiom"])

    def test_parse_lean_diagnostics_with_continuations(self) -> None:
        raw = (
            "QuantumComputationSpecs/Primitives/Arcsin.lean:42:5: error: type mismatch\n"
            "  expected Nat\n"
            "  got Bool\n"
            "QuantumComputationSpecs/Primitives/Arcsin.lean:50:1: warning: unused variable\n"
        )
        diags = parse_lean_diagnostics(raw)
        self.assertEqual(len(diags), 2)
        self.assertEqual(diags[0].line, 42)
        self.assertEqual(diags[0].severity, "error")
        self.assertIn("got Bool", diags[0].message)
        self.assertEqual(diags[1].severity, "warning")

    def test_parse_lean435_prefixed_diagnostics(self) -> None:
        raw = (
            "trace: .> LEAN_PATH=/tmp/lean\n"
            "error: QuantumComputationSpecs/Primitives/Toffoli4T.lean:75:54: Application type mismatch: The argument\n"
            "  h₁₂\n"
            "has type\n"
            "  c₁ ≠ c₂\n"
            "but is expected to have type\n"
            "  Wire n\n"
            "Some required targets logged failures:\n"
            "error: build failed\n"
        )
        diags = parse_lean_diagnostics(raw)
        self.assertEqual(len(diags), 1)
        self.assertEqual(diags[0].file, "QuantumComputationSpecs/Primitives/Toffoli4T.lean")
        self.assertEqual(diags[0].line, 75)
        self.assertEqual(diags[0].col, 54)
        self.assertEqual(diags[0].severity, "error")
        self.assertIn("but is expected to have type", diags[0].message)
        self.assertIn("Wire n", diags[0].message)

    def test_extract_nat_constant(self) -> None:
        code = """
        -- def arcsinK25ConstCost : ℕ := 999999
        def arcsinK25ConstCost : ℕ := 369_800
        """
        val = extract_nat_constant(code, "QuantumComputation.Specs.arcsinK25ConstCost")
        self.assertEqual(val, 369800)


if __name__ == "__main__":
    unittest.main()
