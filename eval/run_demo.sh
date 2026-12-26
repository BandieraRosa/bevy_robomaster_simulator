#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <autoaim_executable> [args...]" >&2
  echo "Example: $0 /path/to/your_autoaim [args...]" >&2
  exit 1
fi

AUTOAIM_BIN="$1"
if [[ ! -x "${AUTOAIM_BIN}" ]] && ! command -v "${AUTOAIM_BIN}" >/dev/null 2>&1; then
  echo "Missing or non-executable auto-aim program: ${AUTOAIM_BIN}" >&2
  exit 1
fi

BEVY_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BEVY_BIN="${BEVY_DIR}/target/release/daedalus"

if [[ ! -x "${BEVY_BIN}" ]]; then
  echo "Missing ${BEVY_BIN}; run 'cargo build --release' in ${BEVY_DIR} first." >&2
  exit 1
fi

AUTOAIM_PID=""
cleanup() {
  if [[ -n "${AUTOAIM_PID}" ]] && kill -0 "${AUTOAIM_PID}" 2>/dev/null; then
    kill "${AUTOAIM_PID}" 2>/dev/null || true
    wait "${AUTOAIM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

rm -f /tmp/talos_ipc_meta /tmp/talos_ipc_image_pool
"$@" &
AUTOAIM_PID=$!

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
