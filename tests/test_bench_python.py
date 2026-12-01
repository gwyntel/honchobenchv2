"""Tests for the bench-python bootstrap (scripts/ensure_bench_python.sh).

The bench must run under a python that can import `tokenizers` (exact
token counting). launch.sh sources the ensure script, which resolves
$HONCHOBENCH_PYTHON, else a repo-local .venv bootstrapped from
requirements.txt, and fails hard otherwise — never a silent chars/4
fallback. These tests pin that wiring with fake pythons (no venv
creation, no network).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENSURE = ROOT / "scripts" / "ensure_bench_python.sh"
LAUNCH = ROOT / "scripts" / "launch.sh"
REQUIREMENTS = ROOT / "requirements.txt"

FAKE_PY_OK = """#!/bin/sh
# Fake python that passes the tokenizers import check.
if [ "$1" = "-c" ]; then
  case "$2" in
    *print\\(tokenizers.__version__\\)*) echo "0.23.3" ;;
  esac
  exit 0
fi
exit 0
"""

FAKE_PY_NO_TOK = """#!/bin/sh
# Fake python that cannot import tokenizers.
exit 1
"""


def _layout_with_fake(tmp: Path, fake_body: str, venv: bool = False) -> Path:
    """Build a minimal repo layout (scripts/ + requirements.txt) in tmp.

    Returns the fake-python path. With venv=True, the fake python is
    also installed as .venv/bin/python.
    """
    scripts = tmp / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(ENSURE, scripts / "ensure_bench_python.sh")
    shutil.copy(REQUIREMENTS, tmp / "requirements.txt")
    fake = tmp / "fake-py"
    fake.write_text(fake_body)
    fake.chmod(0o755)
    if venv:
        venv_py = tmp / ".venv" / "bin" / "python"
        venv_py.parent.mkdir(parents=True)
        shutil.copy(fake, venv_py)
        venv_py.chmod(0o755)
    return fake


def _run_ensure(tmp: Path, extra_env: dict) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(extra_env)
    env.pop("HONCHOBENCH_PYTHON", None)
    env.update({k: v for k, v in extra_env.items()})
    return subprocess.run(
        ["bash", str(tmp / "scripts" / "ensure_bench_python.sh")],
        capture_output=True, text=True, env=env, cwd=tmp,
    )


class TestBenchPythonWiring(unittest.TestCase):
    def test_requirements_pins_tokenizers(self):
        lines = [l.strip() for l in REQUIREMENTS.read_text().splitlines()
                 if l.strip() and not l.strip().startswith("#")]
        pinned = [l for l in lines if l.startswith("tokenizers==")]
        self.assertEqual(len(pinned), 1, f"requirements.txt: {lines}")
        self.assertEqual(pinned[0], "tokenizers==0.23.3")

    def test_launch_sh_sources_ensure_and_uses_bench_py(self):
        text = LAUNCH.read_text()
        self.assertIn("ensure_bench_python.sh", text)
        self.assertIn("BENCH_PY", text)
        bare = re.findall(r"(?<![A-Za-z0-9_$])python3(?![A-Za-z0-9_])", text)
        self.assertEqual(bare, [], "launch.sh must not call bare python3")

    def test_ensure_honors_honchobench_python_override(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fake = _layout_with_fake(tmp, FAKE_PY_OK)
            res = _run_ensure(tmp, {"HONCHOBENCH_PYTHON": str(fake)})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"bench python: {fake}", res.stderr)
            self.assertFalse((tmp / ".venv").exists(),
                             "override must not create a venv")

    def test_ensure_uses_existing_venv_python(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _layout_with_fake(tmp, FAKE_PY_OK, venv=True)
            res = _run_ensure(tmp, {})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("bench python: " + str(tmp / ".venv" / "bin" / "python"),
                          res.stderr)

    def test_ensure_fails_hard_without_tokenizers(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fake = _layout_with_fake(tmp, FAKE_PY_NO_TOK)
            res = _run_ensure(tmp, {"HONCHOBENCH_PYTHON": str(fake)})
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("tokenizers", res.stderr)


if __name__ == "__main__":
    unittest.main()
