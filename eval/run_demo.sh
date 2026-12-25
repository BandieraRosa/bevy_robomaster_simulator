#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <student_executable> [args...]" >&2
  echo "Example: $0 ../bsp-bevy-autoaim/build/release/rm_auto_aim_bevy" >&2
  echo "Example: $0 ../autoaim-demo/build/autoaim_demo" >&2
  exit 1
fi

STUDENT_BIN="$1"
if [[ ! -x "${STUDENT_BIN}" ]]; then
  echo "Missing or non-executable student program: ${STUDENT_BIN}" >&2
  exit 1
fi

BEVY_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BEVY_BIN="${BEVY_DIR}/target/release/daedalus"

if [[ ! -x "${BEVY_BIN}" ]]; then
  echo "Missing ${BEVY_BIN}; run 'cargo build --release' in ${BEVY_DIR} first." >&2
  exit 1
fi

STUDENT_PID=""
cleanup() {
  if [[ -n "${STUDENT_PID}" ]] && kill -0 "${STUDENT_PID}" 2>/dev/null; then
    kill "${STUDENT_PID}" 2>/dev/null || true
    wait "${STUDENT_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$@" &
STUDENT_PID=$!

cd "${BEVY_DIR}"
BEVY_DYLIB_SO="$(find "${BEVY_DIR}/target/release" -name 'libbevy_dylib.so' -print -quit || true)"
RUSTC_LIB="$(rustc --print target-libdir)"
if [[ -n "${BEVY_DYLIB_SO}" ]]; then
  export LD_LIBRARY_PATH="$(dirname "${BEVY_DYLIB_SO}"):${BEVY_DIR}/target/release/deps:${RUSTC_LIB}:${LD_LIBRARY_PATH:-}"
else
  export LD_LIBRARY_PATH="${RUSTC_LIB}:${LD_LIBRARY_PATH:-}"
fi
export BEVY_ASSET_ROOT="${BEVY_DIR}"
export CARGO_MANIFEST_DIR="${BEVY_DIR}"
DAEDALUS_AUTOAIM_ON_START=1 "${BEVY_BIN}"
