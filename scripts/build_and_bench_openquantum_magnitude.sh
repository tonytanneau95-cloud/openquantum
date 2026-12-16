#!/usr/bin/env bash
# Secondary Linux CUDA build & benchmark script for OpenQuantum + Magnitude + Hadamard kernels.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-/workspace/work}"
ICN_DIR="${WORK_DIR}/magnitude-openquantum-icn"
MAG_SRC="${WORK_DIR}/magnitude-src"
PATCH_FILE="${REPO_ROOT}/patches/magnitude_laptop8_optimizer.patch"

mkdir -p "${WORK_DIR}" "${ICN_DIR}/bin" "${ICN_DIR}/catalog" "${ICN_DIR}/runtime" "${REPO_ROOT}/benchmarks"

echo "[1/4] Compiling & running standalone Hadamard CUDA kernels (fwht_kv_hadamard.cu)..."
if command -v nvcc >/dev/null 2>&1; then
  nvcc -O3 -std=c++17 -arch=native -I "${REPO_ROOT}/cuda_kernels" \
    "${REPO_ROOT}/cuda_kernels/fwht_kv_hadamard.cu" -o /tmp/bench_fwht_kv
  /tmp/bench_fwht_kv --json-out "${REPO_ROOT}/benchmarks/linux_cuda_fwht_kv_bench.json"
else
  echo "WARNING: nvcc not found, skipping CUDA micro-benchmark."
fi

echo "[2/4] Ensuring Rust toolchain + Magnitude source..."
if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: cargo is required to compile patched magnitude-inference." >&2
  exit 1
fi
if [ ! -d "${MAG_SRC}/.git" ]; then
  git clone --depth 1 https://github.com/magnitudedev/magnitude.git "${MAG_SRC}"
fi

cd "${MAG_SRC}"
git checkout -- .
git apply --check "${PATCH_FILE}"
git apply "${PATCH_FILE}"
if [ "${ENABLE_HADAMARD_K4V4:-0}" = "1" ]; then
  K4V4_PATCH="${REPO_ROOT}/patches/magnitude_hadamard_rotated_k4v4.patch"
  echo "[2b/4] Applying Hadamard Rotated K4/V4 CUDA patch..."
  git apply --check "${K4V4_PATCH}"
  git apply "${K4V4_PATCH}"
fi

echo "[3/4] Running Magnitude Rust watcher::link tests & release build..."
cargo test --release --manifest-path inference/Cargo.toml -p magnitude-executor --lib experts::watcher::link
cargo build --release --manifest-path inference/Cargo.toml -p magnitude-service-server --bin magnitude-inference

cp -f inference/target/release/magnitude-inference "${ICN_DIR}/bin/magnitude-inference"
python3 - <<PY
import json, pathlib, subprocess
ver = json.loads(subprocess.check_output(["${ICN_DIR}/bin/magnitude-inference", "version", "--json"], text=True))
pathlib.Path("${ICN_DIR}/installation.json").write_text(json.dumps({
    "schemaVersion": 1,
    "nativeBuild": ver["native_build"],
}, indent=2) + "\n")
print("Synced installation.json ->", ver["native_build"])
PY

echo "[4/4] Done. Patched binary staged in ${ICN_DIR}"
