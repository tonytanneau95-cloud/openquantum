"""OpenAI-compatible LLM client and deterministic mock client for dry-runs."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from openquantum.config import LLMConfig


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by an LLM client."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class LLMClient(Protocol):
    """Protocol implemented by live and mock LLM clients."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a completion for the given system and user prompts."""
        ...


class OpenAICompatibleClient:
    """Minimal stdlib client for `/v1/chat/completions` endpoints."""

    def __init__(self, config: LLMConfig, max_retries: int = 2) -> None:
        self.config = config
        self.max_retries = max_retries

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        is_local = "127.0.0.1" in self.config.base_url or "localhost" in self.config.base_url
        api_key = self.config.api_key or ("local" if is_local else "")
        if not api_key:
            raise ValueError(
                "Missing API key. Set OPENAI_API_KEY (or pass --api-key) before running live."
            )

        endpoint = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                choices = raw.get("choices") or []
                if not choices:
                    raise RuntimeError(f"LLM endpoint returned no choices: {raw}")
                message = choices[0].get("message") or {}
                content = str(message.get("content") or "")
                usage = raw.get("usage") or {}
                return LLMResponse(
                    content=content,
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    model=str(raw.get("model") or self.config.model),
                )
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(
                    f"HTTP {exc.code} from {endpoint}: {err_body[:500]}"
                )
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err from exc
            except urllib.error.URLError as exc:
                last_err = RuntimeError(f"Connection error calling {endpoint}: {exc.reason}")
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err from exc

        assert last_err is not None
        raise last_err


class MockLLMClient:
    """Deterministic multi-role mock client for `--dry-run` and unit testing."""

    def __init__(self, cost_def_short: str = "arcsinK25ConstCost") -> None:
        self.cost_def_short = cost_def_short
        self.calls = 0
        self.prover_calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del user_prompt
        self.calls += 1

        if "Harness² Meta-Optimizer" in system_prompt:
            return LLMResponse(
                content=(
                    "```json\n"
                    "{\n"
                    '  "hypothesis": "Adding 4-T Toffoli gadget hints and strict identifier checks reduces errors and cuts T-count.",\n'
                    '  "system_addendum": "Eliminate undefined markers before emitting code and verify clean ancilla reset.",\n'
                    '  "add_tactic_hints": ["Use 4-T measurement-assisted Toffoli gadgets", "Exploit lookup symmetry"],\n'
                    '  "add_architect_guidelines": ["Uncompute intermediate ancillas before staging next lookup"],\n'
                    '  "max_consecutive_repairs": 3,\n'
                    '  "temperature": 0.3,\n'
                    '  "escalate_after_failures": 1\n'
                    "}\n"
                    "```\n"
                ),
                prompt_tokens=90,
                completion_tokens=55,
                model="mock-harness2-proposer",
            )

        if "Critic" in system_prompt:
            return LLMResponse(
                content=(
                    "- Bottleneck: ancilla register wastes qubits across sequential stages.\n"
                    "- Uncomputing intermediate ancillas earlier cuts total spacetime cost."
                ),
                prompt_tokens=60,
                completion_tokens=30,
                model="mock-critic",
            )

        if "Architect" in system_prompt:
            return LLMResponse(
                content=(
                    "1. Reuse clean ancillas via CleanAncilla uncomputation.\n"
                    "2. Replace primitive Toffolis with 4-T measurement-assisted gadgets.\n"
                    "3. Exploit lookup symmetry to halve table depth."
                ),
                prompt_tokens=80,
                completion_tokens=40,
                model="mock-architect",
            )

        self.prover_calls += 1
        evolved = "4-T measurement-assisted" in system_prompt

        if self.prover_calls == 1:
            if evolved:
                lean = (
                    "namespace QuantumComputation.Specs\n"
                    "def arcsinAncillas (p : ArcsinPrec) : ℕ := 52\n"
                    "def arcsinProgram := ()\n"
                    f"def {self.cost_def_short} : ℕ := 420000\n"
                    "theorem arcsin_correctness : True := trivial\n"
                    "theorem arcsin_k25_const_cost : True := trivial\n"
                    "end QuantumComputation.Specs\n"
                )
                return LLMResponse(
                    content=f"Evolved initial attempt:\n```lean\n{lean}```\n",
                    prompt_tokens=115,
                    completion_tokens=55,
                    model="mock-llm",
                )
            # Deliberately emit a broken candidate to exercise the repair loop.
            lean = (
                "namespace QuantumComputation.Specs\n"
                "def arcsinAncillas (p : ArcsinPrec) : ℕ := 64\n"
                f"def {self.cost_def_short} : ℕ := 500000\n"
                "def brokenStep : ℕ := TYPE_ERROR_MARKER\n"
                "end QuantumComputation.Specs\n"
            )
            return LLMResponse(
                content=f"Initial attempt:\n```lean\n{lean}```\n",
                prompt_tokens=120,
                completion_tokens=60,
                model="mock-llm",
            )

        if self.prover_calls == 2:
            cost_val = 280000 if evolved else 500000
            anc_val = 42 if evolved else 60
            lean = (
                "namespace QuantumComputation.Specs\n"
                f"def arcsinAncillas (p : ArcsinPrec) : ℕ := {anc_val}\n"
                "def arcsinProgram := ()\n"
                f"def {self.cost_def_short} : ℕ := {cost_val}\n"
                "theorem arcsin_correctness : True := trivial\n"
                "theorem arcsin_k25_const_cost : True := trivial\n"
                "end QuantumComputation.Specs\n"
            )
            return LLMResponse(
                content=f"Repaired proof:\n```lean\n{lean}```\n",
                prompt_tokens=180,
                completion_tokens=90,
                model="mock-llm",
            )

        if self.prover_calls == 3:
            cost_val = 240000 if evolved else 350000
            anc_val = 36 if evolved else 48
            lean = (
                "namespace QuantumComputation.Specs\n"
                f"def arcsinAncillas (p : ArcsinPrec) : ℕ := {anc_val}\n"
                "def arcsinProgram := ()\n"
                f"def {self.cost_def_short} : ℕ := {cost_val}\n"
                "theorem arcsin_correctness : True := trivial\n"
                "theorem arcsin_k25_const_cost : True := trivial\n"
                "end QuantumComputation.Specs\n"
            )
            return LLMResponse(
                content=f"Optimized circuit:\n```lean\n{lean}```\n",
                prompt_tokens=200,
                completion_tokens=95,
                model="mock-llm",
            )

        cost_val = 220000 if evolved else 310000
        anc_val = 32 if evolved else 40
        lean = (
            "namespace QuantumComputation.Specs\n"
            f"def arcsinAncillas (p : ArcsinPrec) : ℕ := {anc_val}\n"
            "def arcsinProgram := ()\n"
            f"def {self.cost_def_short} : ℕ := {cost_val}\n"
            "theorem arcsin_correctness : True := trivial\n"
            "theorem arcsin_k25_const_cost : True := trivial\n"
            "end QuantumComputation.Specs\n"
        )
        return LLMResponse(
            content=f"Further optimized circuit:\n```lean\n{lean}```\n",
            prompt_tokens=210,
            completion_tokens=100,
            model="mock-llm",
        )
