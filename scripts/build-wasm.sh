#!/usr/bin/env bash
# Build sim-wasm and generate JS bindings into web/src/wasm.
# Usage: scripts/build-wasm.sh [--release]
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE=dev
DIR=debug
if [[ "${1:-}" == "--release" ]]; then
  PROFILE=wasm-release
  DIR=wasm-release
fi

cargo build -p sim-wasm --target wasm32-unknown-unknown --profile "$PROFILE"
wasm-bindgen "target/wasm32-unknown-unknown/$DIR/sim_wasm.wasm" \
  --out-dir web/src/wasm --target web --typescript

if [[ "$PROFILE" == "wasm-release" ]] && command -v wasm-opt >/dev/null; then
  wasm-opt -Os web/src/wasm/sim_wasm_bg.wasm -o web/src/wasm/sim_wasm_bg.wasm
fi
