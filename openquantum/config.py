"""Configuration models for challenges, LLM clients, and discovery runs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding existing env vars."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        os.environ.setdefault(key, val)


@dataclass(frozen=True)
class ChallengeConfig:
    """Parsed Comparator ChallengeJson specification."""

    challenge_module: str
    solution_module: str
    theorem_names: list[str]
    definition_names: list[str]
    permitted_axioms: list[str] = field(
        default_factory=lambda: ["propext", "Quot.sound", "Classical.choice"]
    )
    allow_disproofs: bool = False

    @classmethod
    def from_json(cls, path: Path) -> ChallengeConfig:
        """Load and validate a ChallengeJson file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for req in ("challenge_module", "solution_module", "theorem_names", "definition_names"):
            if req not in raw:
                raise ValueError(f"Challenge JSON missing required field '{req}': {path}")
        return cls(
            challenge_module=str(raw["challenge_module"]),
            solution_module=str(raw["solution_module"]),
            theorem_names=[str(x) for x in raw["theorem_names"]],
            definition_names=[str(x) for x in raw["definition_names"]],
            permitted_axioms=[
                str(x)
                for x in raw.get(
                    "permitted_axioms", ["propext", "Quot.sound", "Classical.choice"]
                )
            ],
            allow_disproofs=bool(raw.get("allow_disproofs", False)),
        )

    @staticmethod
    def module_rel_path(module_name: str) -> Path:
        """Convert a dotted Lean module name (`A.B.C`) into a relative `.lean` path."""
        parts = [part for part in module_name.split(".") if part]
        if not parts:
            raise ValueError(f"Invalid Lean module name: {module_name!r}")
        return Path(*parts[:-1], f"{parts[-1]}.lean")

    def challenge_rel_path(self) -> Path:
        """Relative `.lean` path for `challenge_module`."""
        return self.module_rel_path(self.challenge_module)

    def solution_rel_path(self) -> Path:
        """Relative `.lean` path for `solution_module`."""
        return self.module_rel_path(self.solution_module)

    def cost_definition_name(self) -> str | None:
        """Return the definition name likely representing a numeric cost bound, if any."""
        for name in self.definition_names:
            short = name.rsplit(".", 1)[-1]
            if short.lower().endswith("cost"):
                return name
        return None


@dataclass(frozen=True)
class LLMConfig:
    """Connection settings for an OpenAI-compatible chat completions endpoint."""

    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4.1"
    temperature: float = 0.4
    max_tokens: int = 4096
    timeout_s: int = 120

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.4,
        max_tokens: int = 4096,
        timeout_s: int = 120,
    ) -> LLMConfig:
        """Build an LLMConfig resolving defaults from environment variables and `.env`."""
        load_dotenv()
        resolved_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENQUANTUM_BASE_URL")
            or "https://api.openai.com/v1"
        )
        resolved_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENQUANTUM_API_KEY")
            or ""
        )
        resolved_model = (
            model
            or os.environ.get("OPENQUANTUM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4.1"
        )
        return cls(
            base_url=resolved_url,
            api_key=resolved_key,
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )


@dataclass(frozen=True)
class RunConfig:
    """Execution settings for a discovery loop run."""

    fqc_dir: Path
    challenge_path: Path
    runs_dir: Path = Path("runs")
    max_iters: int = 6
    use_comparator: bool = False
    build_timeout_s: int = 300
    cost_def: str | None = None
    dry_run: bool = False
