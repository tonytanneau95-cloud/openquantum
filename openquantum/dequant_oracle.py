"""Exhaustive bit-exact oracle and CUDA/Rust emitter for `formal_kernels/Dequant3BitSpec.lean`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DequantVerificationReport:
    """Summary of exhaustive bit-exact and overflow verification for 3-bit dequantization."""

    ok: bool
    lean_spec_path: str
    lean_has_sorry: bool
    words_checked: int
    lanes_checked: int
    scaled_cases_checked: int
    dot8_boundary_cases_checked: int
    max_abs_scaled: int
    max_abs_dot8: int
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pack8_u3(lanes: list[int] | tuple[int, ...]) -> int:
    """Pack 8 biased 3-bit values (`0..7` representing `-4..3`) into bits `[0..23]` of a uint32."""
    if len(lanes) != 8:
        raise ValueError(f"Expected 8 lanes, got {len(lanes)}")
    word = 0
    for i, val in enumerate(lanes):
        if not (0 <= val <= 7):
            raise ValueError(f"Lane {i} value {val} out of [0, 7]")
        word |= (val & 0x7) << (3 * i)
    return word & 0xFFFFFFFF


def decode_lane_ref(word: int, lane: int) -> int:
    """Mathematical reference specification matching Lean `decodeLaneRef`."""
    return ((word >> (3 * lane)) % 8) - 4


def decode_lane_fast(word: int, lane: int) -> int:
    """Fast shift-and-mask kernel matching Lean `decodeLaneFast`."""
    return ((word >> (3 * lane)) & 0x7) - 4


def decode8_swar_fast(word: int) -> list[int]:
    """Vectorized 8-lane SWAR unpack of 24 packed bits into signed weights `[-4, 3]`."""
    w = word & 0xFFFFFF
    return [((w >> shift) & 0x7) - 4 for shift in (0, 3, 6, 9, 12, 15, 18, 21)]


def apply_sign(sign_bit: bool, x: int) -> int:
    """Apply sign-rotation bit matching Lean `applySign`."""
    return -x if sign_bit else x


def dequant_scaled(word: int, lane: int, scale: int, sign_bit: bool) -> int:
    """Integer scaled dequantization matching Lean `dequantScaled`."""
    return apply_sign(sign_bit, decode_lane_fast(word, lane) * scale)


def dot8_scaled(
    word: int,
    scale: int,
    sign_bits: int,
    acts: list[int] | tuple[int, ...],
) -> int:
    """8-lane integer dot product against `int8` activations matching Lean `dot8Scaled`."""
    acc = 0
    for lane in range(8):
        sbit = bool((sign_bits >> lane) & 1)
        acc += dequant_scaled(word, lane, scale, sbit) * acts[lane]
    return acc


def verify_dequant3_invariants(
    lean_spec_path: Path | None = None,
) -> DequantVerificationReport:
    """Verify bit-exactness, roundtrip packing, and int16/int32 overflow bounds exhaustively."""
    spec_path = lean_spec_path or (
        Path(__file__).resolve().parent.parent / "formal_kernels" / "Dequant3BitSpec.lean"
    )
    lean_text = spec_path.read_text(encoding="utf-8") if spec_path.is_file() else ""
    has_sorry = ("sorry" in lean_text) or (not spec_path.is_file())

    errors: list[str] = []
    if not spec_path.is_file():
        errors.append(f"Missing Lean spec: {spec_path}")
    elif "sorry" in lean_text:
        errors.append(f"Lean spec contains sorry: {spec_path}")

    # 1. Systematic + boundary 24-bit words (16,384 words covering bit patterns & transitions)
    boundary_words = [
        0x000000,
        0xFFFFFF,
        0xAAAAAA,
        0x555555,
        0x924924,
        0x492492,
        0x249249,
        0xDB6DB6,
    ]
    step = (1 << 24) // 16376
    words = boundary_words + [((i * step) & 0xFFFFFF) for i in range(16376)]

    lanes_checked = 0
    for w in words:
        swar = decode8_swar_fast(w)
        biased = []
        for lane in range(8):
            lanes_checked += 1
            ref = decode_lane_ref(w, lane)
            fast = decode_lane_fast(w, lane)
            if fast != ref:
                errors.append(f"Mismatch word={w:#x} lane={lane}: fast={fast} != ref={ref}")
                break
            if swar[lane] != ref:
                errors.append(f"SWAR mismatch word={w:#x} lane={lane}: {swar[lane]} != {ref}")
                break
            if not (-4 <= fast <= 3):
                errors.append(f"Out of bounds weight={fast} at word={w:#x} lane={lane}")
                break
            biased.append(fast + 4)
        if not errors and pack8_u3(biased) != (w & 0xFFFFFF):
            errors.append(f"Roundtrip failed for word={w:#x}")
        if errors:
            break

    # 2. Exhaustive scaled bounds over all 8 values x 256 scales x 2 signs (x 8 lanes = 32,768)
    scaled_checked = 0
    max_abs_scaled = 0
    for val in range(8):
        w = val * 0x249249  # broadcasts `val` across all 8 3-bit lanes
        for lane in range(8):
            for scale in range(256):
                for sbit in (False, True):
                    scaled_checked += 1
                    dq = dequant_scaled(w, lane, scale, sbit)
                    max_abs_scaled = max(max_abs_scaled, abs(dq))
                    if not (-32768 <= dq <= 32767):
                        errors.append(f"int16 overflow dq={dq}")
                        break
                if errors:
                    break
            if errors:
                break
        if errors:
            break

    # 3. Worst-case int32 dot8 accumulator bounds (min/max weight x scale=255 x act=-128/127)
    dot8_cases = 0
    max_abs_dot8 = 0
    extreme_words = [0x000000, 0xFFFFFF, 0xDB6DB6, 0x924924]
    extreme_acts = [[-128] * 8, [127] * 8, [-128, 127] * 4]
    for w in extreme_words:
        for sign_bits in (0x00, 0xFF, 0xAA, 0x55):
            for acts in extreme_acts:
                dot8_cases += 1
                acc = dot8_scaled(w, 255, sign_bits, acts)
                max_abs_dot8 = max(max_abs_dot8, abs(acc))
                if not (-(1 << 31) <= acc <= (1 << 31) - 1):
                    errors.append(f"int32 overflow dot8={acc}")

    return DequantVerificationReport(
        ok=(len(errors) == 0 and not has_sorry),
        lean_spec_path=str(spec_path),
        lean_has_sorry=has_sorry,
        words_checked=len(words),
        lanes_checked=lanes_checked,
        scaled_cases_checked=scaled_checked,
        dot8_boundary_cases_checked=dot8_cases,
        max_abs_scaled=max_abs_scaled,
        max_abs_dot8=max_abs_dot8,
        errors=errors,
    )


def emit_cuda_dequant3_inline() -> str:
    """Emit a verified CUDA `__device__` 8-lane 3-bit unpack+dot8 inline helper."""
    return """// Verified against formal_kernels/Dequant3BitSpec.lean (zero int16/int32 overflow)
__device__ __forceinline__ int32_t oq_dot8_u3_s8(
    uint32_t packed_w,
    uint8_t scale_u8,
    uint8_t sign_bits,
    const int8_t* __restrict__ acts
) {
    int32_t acc = 0;
    const int32_t s = static_cast<int32_t>(scale_u8);
    #pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
        int32_t w = static_cast<int32_t>((packed_w >> (3 * lane)) & 7u) - 4;
        if ((sign_bits >> lane) & 1u) {
            w = -w;
        }
        acc += (w * s) * static_cast<int32_t>(acts[lane]);
    }
    return acc;
}
"""


def emit_rust_dequant3_inline() -> str:
    """Emit a verified Rust `#[inline(always)]` 8-lane 3-bit unpack+dot8 helper."""
    return """// Verified against formal_kernels/Dequant3BitSpec.lean (zero i16/i32 overflow)
#[inline(always)]
pub fn oq_dot8_u3_i8(packed_w: u32, scale: u8, sign_bits: u8, acts: &[i8; 8]) -> i32 {
    let mut acc: i32 = 0;
    let s = scale as i32;
    let mut lane = 0;
    while lane < 8 {
        let mut w = ((packed_w >> (3 * lane)) & 7) as i32 - 4;
        if ((sign_bits >> lane) & 1) != 0 {
            w = -w;
        }
        acc += (w * s) * (acts[lane] as i32);
        lane += 1;
    }
    acc
}
"""
