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

echo "=== [1/5] Checking system packages & Git >= 2.27 ==="
if command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq git curl unzip python3 software-properties-common >/dev/null

  # Lake requires git >= 2.27 for --filter=blob:none partial clones (Ubuntu 20.04 ships 2.25.1).
  GIT_VER=$(git --version | awk '{print $3}')
  if [ "$(printf '%s\n' "2.27.0" "$GIT_VER" | sort -V | head -n1)" != "2.27.0" ]; then
    echo "Upgrading git ($GIT_VER < 2.27.0) via ppa:git-core/ppa..."
    $SUDO add-apt-repository -y ppa:git-core/ppa >/dev/null
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq git >/dev/null
  fi
fi

# Pick best available Python >= 3.10
PY=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; assert sys.version_info >= (3, 10)' 2>/dev/null; then
      PY="$(command -v "$cand")"
      break
    fi
  fi
done
if [ -z "$PY" ]; then
  echo "ERROR: Python >= 3.10 is required." >&2
  exit 1
fi
echo "Using Python: $PY ($($PY --version))"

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
if "$PY" -c "import setuptools" 2>/dev/null && "$PY" -m pip --version >/dev/null 2>&1; then
  "$PY" -m pip install --no-build-isolation --no-deps -e . 2>/dev/null \
    || "$PY" -m pip install --break-system-packages --no-build-isolation --no-deps -e . 2>/dev/null \
    || true
fi

# Always install a clean /usr/local/bin/openquantum wrapper bound to Python >= 3.10.
WRAPPER_DIR="/usr/local/bin"
if [ ! -w "$WRAPPER_DIR" ]; then
  WRAPPER_DIR="$HOME/.local/bin"
  mkdir -p "$WRAPPER_DIR"
fi
cat > "$WRAPPER_DIR/openquantum" << WRAP
#!/usr/bin/env bash
export PYTHONPATH="$WORKSPACE_DIR/openquantum:\${PYTHONPATH:-}"
exec "$PY" -m openquantum "\$@"
WRAP
chmod +x "$WRAPPER_DIR/openquantum"

"$WRAPPER_DIR/openquantum" install-challenges --fqc-dir vendor/formal-quantum-computation

if [ "$USE_LOCAL_VLLM" = "1" ]; then
  if "$PY" -c "import vllm" 2>/dev/null; then
    echo "Starting local vLLM OpenAI server on http://127.0.0.1:8000/v1 ($VLLM_MODEL)..."
    nohup "$PY" -m vllm.entrypoints.openai.api_server \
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
  openquantum demo
  openquantum evolve
  openquantum go
  openquantum ui
EOF
