#!/usr/bin/env bash
# @author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/../bin}"
ARCH="${HIP_OFFLOAD_ARCH:-gfx1201}"
JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"

mkdir -p "$OUT_DIR"

compile_one() {
    local src="$1"
    local name
    name="$(basename "$src" .hip)"
    local out="${OUT_DIR}/${name}.so"
    echo "[build] ${name}.hip -> ${out} (${ARCH})"
    hipcc -O3 -shared -fPIC --offload-arch="${ARCH}" "$src" -o "$out"
}

export -f compile_one
export OUT_DIR ARCH

find "$SCRIPT_DIR" -maxdepth 1 -name '*.hip' -print0 \
    | sort -z \
    | xargs -0 -n 1 -P "$JOBS" bash -c 'compile_one "$1"' _

echo "[build] Compiled $(ls -1 "${OUT_DIR}"/*.so | wc -l) RDNA4 HIP kernels into ${OUT_DIR}"
