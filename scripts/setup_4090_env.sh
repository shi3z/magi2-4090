#!/usr/bin/env bash
# Build the Python environment for the single-GPU (RTX 4090) path, without Docker.
#
# The 2-GPU launcher runs inside the sandai/magi-2-preview image.  This script builds the
# same dependency set in a plain virtualenv so that scripts/run_local_4090.sh can run on a
# desktop that has only the NVIDIA driver.  Differences from the image, all deliberate:
#
#   * FlashAttention-2 only.  The hopper (FA3) backend is not built: it needs sm_90.
#   * MagiAttention is installed without its FFA kernels and comm module.  The
#     preview model uses only its FA2 sink wrapper (fa2_interface_with_sink), which calls
#     the stock flash_attn kernels and corrects the output with the sink term.
#
# Usage:  scripts/setup_4090_env.sh            (venv goes to ../magi2_deps/venv)
#         MAGI2_VENV=/path/to/venv scripts/setup_4090_env.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPS="${MAGI2_DEPS:-$(dirname "$REPO")/magi2_deps}"
VENV="${MAGI2_VENV:-$DEPS/venv}"
MAGI_ATTENTION_REF=2c6413571c2cac6a80d1f85a434c6713fe0f5286
MAGI_COMPILER_REF=5950612ddf1205f9ba9c3238a8f02a078023e15c
FLASH_ATTN_REF=v2.8.3

command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
mkdir -p "$DEPS"
[[ -d "$VENV" ]] || uv venv --python 3.12 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

uv pip install torch torchvision
grep -vE '^(torch|torchvision|torchaudio)([=<>]|$)' "$REPO/requirements.txt" > "$DEPS/requirements-no-torch.txt"
uv pip install -r "$DEPS/requirements-no-torch.txt" soundfile setuptools wheel ninja packaging psutil

fetch() {  # fetch <url> <dir> <ref>
  [[ -d "$2/.git" ]] || git clone "$1" "$2"
  git -C "$2" fetch --depth 1 origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q "$3"
}

# Memory: with torch >= 2.15 headers one nvcc job peaks at about 5 GB per target
# architecture.  The flash-attn default (4 architectures x 4 nvcc threads per job) with
# MAX_JOBS=10 reached 107 GB here and made systemd-oomd kill the whole terminal session.
# Hence: one architecture (sm_80 code is what sm_89 runs), one nvcc thread, few jobs.
# The build still takes a while; run this script under systemd-run/nohup if in doubt.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-6}" NVCC_THREADS=1

# FlashAttention-2, compiled from source.  The sdist asks for -std=c++17, but the headers
# of torch >= 2.15 need C++20 (std::strong_ordering), so the flag is patched first.
if ! python -c "import flash_attn" 2>/dev/null; then
  [[ -d "$DEPS/flash-attention/.git" ]] || \
    git clone --recursive --depth 1 -b "$FLASH_ATTN_REF" https://github.com/Dao-AILab/flash-attention.git "$DEPS/flash-attention"
  sed -i 's/-std=c++17/-std=c++20/g' "$DEPS/flash-attention/setup.py"
  (cd "$DEPS/flash-attention" && FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80 python setup.py bdist_wheel)
  uv pip install --no-deps "$DEPS"/flash-attention/dist/flash_attn-*.whl
fi

fetch https://github.com/SandAI-org/MagiAttention.git "$DEPS/MagiAttention" "$MAGI_ATTENTION_REF"
fetch https://github.com/SandAI-org/MagiCompiler.git "$DEPS/MagiCompiler" "$MAGI_COMPILER_REF"

# MagiAttention: only the small host/CUDA helper module (magi_attn_ext) is built -- the
# package cannot be imported without it.  The FFA kernels and the comm module (sm_90,
# NVSHMEM) are skipped.  Its CMake file also needs the C++20 patch.
sed -i 's/CXX_STANDARD 17/CXX_STANDARD 20/; s/CUDA_STANDARD 17/CUDA_STANDARD 20/' \
  "$DEPS/MagiAttention/magi_attention/csrc/extensions/CMakeLists.txt"
rm -rf "$DEPS/MagiAttention/magi_attention/csrc/extensions/build"
MAGI_ATTENTION_PREBUILD_FFA=0 MAGI_ATTENTION_SKIP_MAGI_ATTN_COMM_BUILD=1 MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY=80 \
  uv pip install --no-build-isolation --no-deps "$DEPS/MagiAttention"
uv pip install debugpy expecttest hypothesis
uv pip install --no-build-isolation --no-deps "$DEPS/MagiAttention/extensions"
uv pip install -r "$DEPS/MagiCompiler/requirements.txt"
uv pip install --no-build-isolation --no-deps "$DEPS/MagiCompiler"

# SageAttention for MAGI2_ATTN_SAGE=fp8|fp16 (approximate attention, the launcher default).
# MAGI2_BUILD_SAGE=0 skips it; the launcher then uses exact FlashAttention-2.
# Built for sm_89 only, C++20 like flash-attn, few jobs to keep RAM in check.
if [[ "${MAGI2_BUILD_SAGE:-1}" == 1 ]]; then
  fetch https://github.com/thu-ml/SageAttention.git "$DEPS/SageAttention" "${SAGE_ATTENTION_REF:-eed55afe8c3213a2e32a7d6aec150fd79d6e49f5}"
  sed -i 's/-std=c++17/-std=c++20/g' "$DEPS/SageAttention/setup.py"
  ( cd "$DEPS/SageAttention" && rm -rf build dist \
    && TORCH_CUDA_ARCH_LIST=8.9 EXT_PARALLEL=2 MAX_JOBS="${MAX_JOBS:-4}" NVCC_APPEND_FLAGS="--threads 1" \
       python setup.py bdist_wheel \
    && uv pip install --no-deps dist/sageattention-*.whl )
fi

python - <<'EOF'
import torch, triton, flash_attn
from magi_attn_extensions.fa2_interface_with_sink import fa2_varlen_func_with_sink  # noqa: F401
import magi_compiler  # noqa: F401
print(f"torch {torch.__version__} cuda {torch.version.cuda} triton {triton.__version__} flash_attn {flash_attn.__version__}")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
EOF
echo "environment ready: $VENV"
