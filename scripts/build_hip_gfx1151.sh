#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ARCH="${HIP_ARCH:-gfx1151}"

# 1. Auto-detect ROCm LLVM clang++ (supports system ROCm or Python rocm_sdk_core venvs)
if [[ -n "${HIP_CLANG:-}" ]]; then
  CLANG="$HIP_CLANG"
elif [[ -x /opt/rocm/llvm/bin/clang++ ]]; then
  CLANG="/opt/rocm/llvm/bin/clang++"
elif command -v amdclang++ >/dev/null 2>&1; then
  CLANG="$(command -v amdclang++)"
else
  CLANG="$(find /opt/rocm* "$HOME/.venvs" -maxdepth 10 -path "*/llvm/bin/clang++" 2>/dev/null | head -n 1 || true)"
fi

if [[ -z "${CLANG:-}" || ! -x "$CLANG" ]]; then
  echo "ERROR: ROCm clang++ not found. Set HIP_CLANG=/path/to/llvm/bin/clang++" >&2
  exit 1
fi

# 2. Auto-detect libamdhip64 directory (ROCM_LIB_DIR override supported)
if [[ -n "${ROCM_LIB_DIR:-}" ]]; then
  ROCM_LIB="$ROCM_LIB_DIR"
elif [[ -d /opt/rocm/lib ]] && ls /opt/rocm/lib/libamdhip64.so* >/dev/null 2>&1; then
  ROCM_LIB="/opt/rocm/lib"
else
  ROCM_LIB="$(dirname "$(find /opt/rocm* "$HOME/.venvs" -maxdepth 10 -name "libamdhip64.so.*" 2>/dev/null | head -n 1 || true)")"
fi

if [[ -z "${ROCM_LIB:-}" || "$ROCM_LIB" == "." || ! -d "$ROCM_LIB" ]]; then
  echo "ERROR: libamdhip64.so not found. Set ROCM_LIB_DIR=/opt/rocm/lib" >&2
  exit 1
fi

HIP_SO="$(basename "$(ls "$ROCM_LIB"/libamdhip64.so* 2>/dev/null | head -n 1)")"

# 3. Compile gfx1151 HIP kernels -> embedded .hsaco
echo "[build] Compiling hip/qwen4_core_gfx1151.hip -> hip/qwen4_core_gfx1151.hsaco (arch=$ARCH)"
"$CLANG" -x hip --offload-arch="$ARCH" --cuda-device-only -nogpuinc -O3 -ffast-math \
  -c hip/qwen4_core_gfx1151.hip -o hip/qwen4_core_gfx1151.hsaco

# 4. Build Rust release binaries (auto-fallback linker if system cc is missing)
EXTRA_RUSTFLAGS="-L native=$ROCM_LIB -C link-arg=-Wl,-rpath,$ROCM_LIB -C link-arg=-l:$HIP_SO"
if ! command -v cc >/dev/null 2>&1; then
  if [[ -n "${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER:-}" ]]; then
    :
  elif [[ -x /home/evo/ciru-switch/toolchain/cc_wrap.sh ]]; then
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="/home/evo/ciru-switch/toolchain/cc_wrap.sh"
  else
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="${CLANG%++}"
  fi
fi

echo "[build] Building release binaries (ROCM_LIB=$ROCM_LIB, HIP_SO=$HIP_SO)"
RUSTFLAGS="${RUSTFLAGS:-} $EXTRA_RUSTFLAGS" cargo build --release --bin qwen4_hip --bin qwen4_pack
echo "[build] Done: $ROOT_DIR/target/release/qwen4_hip"
