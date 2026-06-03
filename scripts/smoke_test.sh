#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON:-python}"
PYTHONPATH="$PWD" "$PYTHON_BIN" -m py_compile $(find compose review evaluation orchestrator scripts -name '*.py' -print)
PYTHONPATH="$PWD" "$PYTHON_BIN" scripts/smoke_core.py
