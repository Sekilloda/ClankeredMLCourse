#!/usr/bin/env bash
# Convenience wrapper script to compile all LaTeX course materials
# and delete intermediate auxiliary files.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -f "./venv_mac/bin/python" ]; then
    PYTHON_EXEC="./venv_mac/bin/python"
else
    PYTHON_EXEC="python3"
fi

exec "$PYTHON_EXEC" tools/compile_latex.py "$@"
