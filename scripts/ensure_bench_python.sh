#!/usr/bin/env bash
# ensure_bench_python.sh — resolve the python that runs the bench, and
# guarantee it can import `tokenizers` (exact token counting; without it
# every budget decision silently falls back to chars/4).
#
# Meant to be SOURCED from scripts/launch.sh (it sets BENCH_PY in the
# caller's shell), but safe to run standalone to check (`bash
# scripts/ensure_bench_python.sh` prints the chosen python and exits 0).
#
# Resolution order:
#   1. $HONCHOBENCH_PYTHON — explicit override, used as-is (must still
#      import tokenizers; this is an escape hatch, not a silent fallback).
#   2. Repo-local .venv/bin/python, if it exists and imports tokenizers.
#   3. Otherwise create .venv (python3 -m venv) and pip install
#      requirements.txt into it, then use it.
# Anything else is a hard failure: a bench run must never silently
# budget on the chars/4 fallback.
set -uo pipefail

_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
_VENV_PY="$_REPO_ROOT/.venv/bin/python"

_has_tokenizers() { "$1" -c "import tokenizers" 2>/dev/null; }

if [ -n "${HONCHOBENCH_PYTHON:-}" ]; then
  BENCH_PY="$HONCHOBENCH_PYTHON"
  if ! _has_tokenizers "$BENCH_PY"; then
    echo "ERROR: HONCHOBENCH_PYTHON=$BENCH_PY cannot import tokenizers — install it there or unset the override" >&2
    return 1 2>/dev/null || exit 1
  fi
elif [ -x "$_VENV_PY" ] && _has_tokenizers "$_VENV_PY"; then
  BENCH_PY="$_VENV_PY"
else
  if [ ! -x "$_VENV_PY" ]; then
    echo "creating bench venv at $_REPO_ROOT/.venv ..." >&2
    python3 -m venv "$_REPO_ROOT/.venv" || {
      echo "ERROR: python3 -m venv failed — install python3-venv, or set HONCHOBENCH_PYTHON to a python with tokenizers" >&2
      return 1 2>/dev/null || exit 1
    }
  fi
  echo "installing requirements into $_REPO_ROOT/.venv ..." >&2
  "$_VENV_PY" -m pip install -q -r "$_REPO_ROOT/requirements.txt" || {
    echo "ERROR: pip install -r requirements.txt failed in $_REPO_ROOT/.venv" >&2
    return 1 2>/dev/null || exit 1
  }
  if ! _has_tokenizers "$_VENV_PY"; then
    echo "ERROR: .venv python still cannot import tokenizers after install" >&2
    return 1 2>/dev/null || exit 1
  fi
  BENCH_PY="$_VENV_PY"
fi

export BENCH_PY
echo "bench python: $BENCH_PY (tokenizers $( "$BENCH_PY" -c "import tokenizers; print(tokenizers.__version__)" ))" >&2
