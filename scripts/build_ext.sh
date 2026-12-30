#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYO3_PYTHON="${PYO3_PYTHON:-$ROOT/.venv/bin/python}"

cargo build --manifest-path "$ROOT/Cargo.toml" -p sg_py --release "$@"

EXT_SUFFIX="$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
if [[ -f "$ROOT/target/release/lib_core.so" ]]; then
  LIB_PATH="$ROOT/target/release/lib_core.so"
elif [[ -f "$ROOT/target/release/lib_core.dylib" ]]; then
  LIB_PATH="$ROOT/target/release/lib_core.dylib"
elif [[ -f "$ROOT/target/release/_core.dll" ]]; then
  LIB_PATH="$ROOT/target/release/_core.dll"
else
  echo "Error: compiled _core library not found under $ROOT/target/release" >&2
  exit 1
fi

cp "$LIB_PATH" "$ROOT/src/scarlet_gambit_ai/_core${EXT_SUFFIX}"
echo "Installed $ROOT/src/scarlet_gambit_ai/_core${EXT_SUFFIX}"
