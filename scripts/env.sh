#!/usr/bin/env bash
# Helper environment script for SIR_RNN.
# Usage: source scripts/env.sh

export PATH="$HOME/.local/bin:$PATH"

_SIR_RNN_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_SIR_RNN_ROOT="$(cd "${_SIR_RNN_SCRIPT_DIR}/.." && pwd)"

if [ -f "${_SIR_RNN_ROOT}/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${_SIR_RNN_ROOT}/.venv/bin/activate"
fi

unset _SIR_RNN_SCRIPT_DIR _SIR_RNN_ROOT
