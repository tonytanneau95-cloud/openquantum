#!/usr/bin/env bash
set -euo pipefail

# One-click bootstrap for RunPod / Ubuntu Cloud Pods
# Usage:
#   curl -sSL https://raw.githubusercontent.com/tonytanneau95-cloud/openquantum/main/scripts/runpod_bootstrap.sh | bash
# Optional env vars:
#   WORKSPACE_DIR=/workspace
#   USE_LOCAL_VLLM=1
#   VLLM_MODEL=Qwen/Qwen2.5-Coder-32B-Instruct

WORKSPACE_DIR="${WORKSPACE_DIR:-$(pwd)}"
OPENQUANTUM_REPO="${OPENQUANTUM_REPO:-https://github.com/tonytanneau95-cloud/openquantum.git}"
FQC_REPO="${FQC_REPO:-https://github.com/google-deepmind/formal-quantum-computation.git}"
USE_LOCAL_VLLM="${USE_LOCAL_VLLM:-0}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-Coder-32B-Instruct}"

echo "=== [1/5] Checking system packages ==="
if command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq git curl unzip python3 python3-pip >/dev/null
fi

echo "=== [2/5] Installing elan / Lean 4 ==="
if ! command -v elan >/dev/null 2>&1; then
  curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y
fi
export PATH="$HOME/.elan/bin:$PATH"

echo "=== [3/5] Cloning repositories into $WORKSPACE_DIR ==="
mkdir -p "$WORKSPACE_DIR"
if [ ! -d "$WORKSPACE_DIR/openquantum/.git" ]; then
  git clone "$OPENQUANTUM_REPO" "$WORKSPACE_DIR/openquantum"
else
  git -C "$WORKSPACE_DIR/openquantum" pull --ff-only || true
fi

cd "$WORKSPACE_DIR/openquantum"
mkdir -p vendor
if [ ! -d "vendor/formal-quantum-computation/.git" ]; then
  git clone "$FQC_REPO" vendor/formal-quantum-computation
fi

echo "=== [4/5] Fetching Mathlib4 / Physlib cache ==="
pushd vendor/formal-quantum-computation >/dev/null
lake exe cache get
popd >/dev/null

echo "=== [5/5] Installing openquantum & mini-challenges ==="
pip3 install --no-build-isolation --no-deps -e .
python3 -m openquantum install-challenges --fqc-dir vendor/formal-quantum-computation

if [ "$USE_LOCAL_VLLM" = "1" ]; then
  if python3 -c "import vllm" 2>/dev/null; then
    echo "Starting local vLLM OpenAI server on http://127.0.0.1:8000/v1 ($VLLM_MODEL)..."
    nohup python3 -m vllm.entrypoints.openai.api_server \
      --model "$VLLM_MODEL" \
      --host 127.0.0.1 \
      --port 8000 > /tmp/vllm_server.log 2>&1 &
    export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
    export OPENAI_API_KEY="local-vllm"
    export OPENQUANTUM_MODEL="$VLLM_MODEL"
  else
    echo "NOTE: USE_LOCAL_VLLM=1 set, but vllm is not installed. Run: pip install vllm"
  fi
fi

cat << 'EOF'

Bootstrap complete! Next commands:
  export PATH="$HOME/.elan/bin:$PATH"
  export OPENAI_BASE_URL="https://api.openai.com/v1"   # or http://127.0.0.1:8000/v1 for vLLM
  export OPENAI_API_KEY="sk-..."
  export OPENQUANTUM_MODEL="gpt-4.1"

  # 1. Run evolutionary multi-agent discovery
  python3 -m openquantum run \
    --challenge vendor/formal-quantum-computation/QuantumComputationSpecs/ChallengeJsons/Primitives/MiniSBox4ConstCost.json \
    --fqc-dir vendor/formal-quantum-computation \
    --multi-agent \
    --use-comparator \
    --max-iters 12

  # 2. Launch live dashboard (forward port 8765 in RunPod)
  python3 -m openquantum serve --runs-dir runs --host 0.0.0.0 --port 8765

  # 3. Export RLVR dataset
  python3 -m openquantum export-dataset --runs-dir runs --out runs/rlvr.jsonl
EOF
