#!/usr/bin/env bash
set -euo pipefail

# Install elan / Lean 4 toolchain if not already present.
if ! command -v elan >/dev/null 2>&1; then
  curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y
fi

export PATH="$HOME/.elan/bin:$PATH"

# Clone google-deepmind/formal-quantum-computation into vendor/ if absent.
mkdir -p vendor
if [ ! -d "vendor/formal-quantum-computation/.git" ]; then
  git clone https://github.com/google-deepmind/formal-quantum-computation.git vendor/formal-quantum-computation
fi

# Fetch precompiled Mathlib4 / Physlib cache to avoid building from scratch.
pushd vendor/formal-quantum-computation >/dev/null
lake exe cache get
popd >/dev/null

# Install openquantum in editable mode (no external dependencies required).
pip install --no-build-isolation --no-deps -e .

echo "openquantum devcontainer setup complete."
