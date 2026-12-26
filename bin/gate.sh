#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/bin/python" ]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="python3"
fi

echo "[gate] 1/2 Running full test suite (tests)..."
"$PYTHON" -m unittest discover -s tests -v

echo "[gate] 2/2 Running diff-risk & locked-test gate..."
"$PYTHON" scripts/check_gate.py --strict-contracts "$@"
"$PYTHON" scripts/check_gate.py --stamp-gate "$@"
