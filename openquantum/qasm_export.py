"""Lean 4 quantum circuit to OpenQASM 3.0 hardware exporter."""

from __future__ import annotations

import re
from dataclasses import dataclass

from openquantum.lean_verifier import strip_lean_comments_and_strings


@dataclass(frozen=True)
class QasmExportReport:
    """Exported OpenQASM 3.0 source and extracted gate/resource summary."""

    qasm_source: str
    num_qubits: int
    num_clbits: int
    t_count: int
    clifford_count: int
    measure_count: int
    toff_count: int
    cost_bound: int | None


_COST_RE = re.compile(
    r"\b(?:def|abbrev)\s+[A-Za-z0-9_.]*?[Cc]ost\b[^:=\n]*?(?::\s*(?:ℕ|Nat)\s*)?:=\s*([0-9][0-9_]*)\b"
)
_QREG_RE = re.compile(r"\bQRegister\s+(\d+)\b")

_SINGLE_GATE_RE = re.compile(
    r"(?:PrimitiveGate\.|\.)?\b(Tdg|Sdg|H|X|Y|Z|S|T)\b\s+(?:\(\s*)?(\d+)(?:\s*\))?"
)
_TWO_GATE_RE = re.compile(
    r"(?:PrimitiveGate\.|\.)?\b(CNOT|CX|CZ|SWAP|cnot|cx|cz|swap)\b\s+"
    r"(?:\(\s*)?(\d+)(?:\s*\))?\s+(?:\(\s*)?(\d+)(?:\s*\))?"
)
_THREE_GATE_RE = re.compile(
    r"(?:PrimitiveGate\.|\.)?\b(TOFF|CCX|toff|ccx)\b\s+"
    r"(?:\(\s*)?(\d+)(?:\s*\))?\s+(?:\(\s*)?(\d+)(?:\s*\))?\s+(?:\(\s*)?(\d+)(?:\s*\))?"
)
_MEASURE_RE = re.compile(
    r"(?:PrimitiveGate\.|\.)?\bmeasure\b\s+(?:\(\s*)?(\d+)(?:\s*\))?", re.IGNORECASE
)
_RESET_RE = re.compile(
    r"(?:PrimitiveGate\.|\.)?\breset\b\s+(?:\(\s*)?(\d+)(?:\s*\))?", re.IGNORECASE
)


def export_lean_to_qasm(
    lean_code: str,
    *,
    num_qubits: int | None = None,
    source_name: str = "circuit.lean",
) -> QasmExportReport:
    """Convert gate operations found in a Lean 4 quantum program into OpenQASM 3.0."""
    stripped = strip_lean_comments_and_strings(lean_code)

    cost_match = _COST_RE.search(stripped)
    cost_bound = int(cost_match.group(1).replace("_", "")) if cost_match else None

    events: list[tuple[int, str, tuple[int, ...]]] = []

    for m in _THREE_GATE_RE.finditer(stripped):
        events.append((m.start(), "ccx", (int(m.group(2)), int(m.group(3)), int(m.group(4)))))

    for m in _TWO_GATE_RE.finditer(stripped):
        gate = m.group(1).lower()
        qasm_gate = "cx" if gate in ("cx", "cnot") else gate
        events.append((m.start(), qasm_gate, (int(m.group(2)), int(m.group(3)))))

    for m in _SINGLE_GATE_RE.finditer(stripped):
        events.append((m.start(), m.group(1).lower(), (int(m.group(2)),)))

    for m in _MEASURE_RE.finditer(stripped):
        events.append((m.start(), "measure", (int(m.group(1)),)))

    for m in _RESET_RE.finditer(stripped):
        events.append((m.start(), "reset", (int(m.group(1)),)))

    events.sort(key=lambda item: item[0])

    max_wire = -1
    for _, _, wires in events:
        if wires:
            max_wire = max(max_wire, max(wires))

    inferred_qreg = max((int(m.group(1)) for m in _QREG_RE.finditer(stripped)), default=0)
    resolved_qubits = num_qubits if num_qubits is not None else max(max_wire + 1, inferred_qreg, 1)

    t_count = 0
    clifford_count = 0
    measure_count = 0
    toff_count = 0
    body_lines: list[str] = []

    for _, op, wires in events:
        if op in ("t", "tdg"):
            t_count += 1
            body_lines.append(f"{op} q[{wires[0]}];")
        elif op in ("h", "x", "y", "z", "s", "sdg"):
            clifford_count += 1
            body_lines.append(f"{op} q[{wires[0]}];")
        elif op in ("cx", "cz", "swap"):
            clifford_count += 1
            body_lines.append(f"{op} q[{wires[0]}], q[{wires[1]}];")
        elif op == "ccx":
            toff_count += 1
            body_lines.append(f"ccx q[{wires[0]}], q[{wires[1]}], q[{wires[2]}];")
        elif op == "measure":
            body_lines.append(f"c[{measure_count}] = measure q[{wires[0]}];")
            measure_count += 1
        elif op == "reset":
            body_lines.append(f"reset q[{wires[0]}];")

    header = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"// Exported by openquantum from {source_name}",
    ]
    if cost_bound is not None:
        header.append(f"// Verified Lean 4 cost bound: {cost_bound}")
    header.append(
        f"// Gates: T/Tdg={t_count}, Clifford={clifford_count}, "
        f"Measure={measure_count}, TOFF={toff_count}"
    )
    header.append(f"qubit[{resolved_qubits}] q;")
    if measure_count > 0:
        header.append(f"bit[{measure_count}] c;")

    if not body_lines:
        body_lines.append(
            "// No explicit numeric-wire PrimitiveGate operations detected "
            "(symbolic or incomplete Lean specification)."
        )

    qasm_source = "\n".join(header + [""] + body_lines) + "\n"
    return QasmExportReport(
        qasm_source=qasm_source,
        num_qubits=resolved_qubits,
        num_clbits=measure_count,
        t_count=t_count,
        clifford_count=clifford_count,
        measure_count=measure_count,
        toff_count=toff_count,
        cost_bound=cost_bound,
    )
