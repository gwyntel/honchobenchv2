#!/usr/bin/env python3
"""HonchoBench orchestrator — benchmark Plexus aliases against honcho's real stack.

Runs honcho's OWN bench suite (longmem, locomo, beam, oolong, molecular,
coverage) against a list of Plexus model aliases. For each alias it starts a
fresh honcho stack (harness: Docker Postgres/Redis + API + deriver), routes
every LLM role through that alias, runs the runners, tears down, and aggregates
per-alias numbers. Portable: identical on a laptop or a GitHub Actions runner.

Env contract:
    HONCHOBENCH_ALIASES      comma-separated aliases (required)
    HONCHOBENCH_BASE_URL     OpenAI-compatible gateway (default: Plexus)
    HONCHOBENCH_API_KEY_ENV  env var holding the key (default: PLEXUS_API_KEY)
    HONCHOBENCH_RUN_PAID     0|1 — gate paid aliases (default 0)
    HONCHOBENCH_FREE_ALIAS   alias allowed when RUN_PAID=0 (default: provocative-qwen3.6-35b)
    HONCHOBENCH_START        harness|manual (default harness)
    HONCHOBENCH_LIMIT        optional per-runner cap for smoke runs
    HONCHOBENCH_OUT          report dir (default reports/)

Judge keys (decision models via Plexus /v1/decisions, not chat judges):
    HONCHOBENCH_DECISION_MODEL (default cloudflare/clef-flash),
    HONCHOBENCH_BASE_URL, PLEXUS_API_KEY (via HONCHOBENCH_API_KEY_ENV).
    The legacy chat-judge vars (BEAM_JUDGE_MODEL, LONGMEM_JUDGE_MODEL,
    LOCOMO_JUDGE_MODEL) are superseded — the vendored runners are patched
    (scripts/patch_honcho.py) to route judging through decision models.
    Clef-style budget: HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS (default 14248
    estimated server input tokens; over-budget rows terminal-skip, see
    bench/budget.py), HONCHOBENCH_CLEF_TOKENIZER_JSON (real clef
    tokenizer.json for exact counts; HONCHOBENCH_RUNE_TOKENIZER_JSON for
    Rune rows — one tokenizer per judge model, else conservative chars
    fallback with a warning).
    Clef-style auth: PLEXUS_ADMIN_KEY (env only) makes launch.sh issue a
    scoped per-run key (scripts/bench_key.py) and revoke it at run end;
    without it the static .bench_plexus_key is used with a warning.

The model-under-test is the alias (set on every honcho role). The judge models
are separate (routed through Plexus via scripts/patch_honcho.py + the env vars
above). Run `python scripts/patch_honcho.py` once after vendoring honcho.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .build_harness_env import render_harness_dotenv
from .env import honcho_env_for_alias
from .reports import write_results

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "_vendor" / "honcho"
BENCH = VENDOR / "tests" / "bench"

DEFAULT_BASE_URL = "https://plexus.nebulosa-bass.ts.net/v1"
DEFAULT_API_KEY_ENV = "PLEXUS_API_KEY"
DEFAULT_FREE_ALIAS = "provocative-qwen3.6-35b"
DEFAULT_HONCHO_PORT = 8000


def parse_aliases() -> list[str]:
    raw = os.environ.get("HONCHOBENCH_ALIASES", "")
    return [a.strip() for a in raw.split(",") if a.strip()]


def _parse_runners(raw: str) -> set[str]:
    """Split HONCHOBENCH_RUNNERS on commas, stripping whitespace.

    文言：逗號之旁或有空格，不去之則名不符而誤跳。
    """
    return {r.strip() for r in raw.split(",") if r.strip()}


def _limit() -> str | None:
    """Return the per-runner cap for smoke runs (None if unset)."""
    n = os.environ.get("HONCHOBENCH_LIMIT", "").strip()
    return n or None


# ---------------------------------------------------------------------------
# Runner definitions. Each is a template of argv fragments; `{...}` is
# interpolated per alias. cwd is always _vendor/honcho; `uv run` supplies deps.
# ---------------------------------------------------------------------------
# Deriver-queue patience, in seconds, for the three runners that wait on
# it (longmem / locomo / beam). Upstream defaults are 600 for locomo and
# beam and 10000 for longmem; 600 killed locomo + beam on every alias in
# the Nov 27 run, when dream deductions started succeeding slowly
# (37–70s each) instead of failing fast. 10000 is longmem's precedent —
# the patient end of what the codebase already does. There is no
# disable: the same value also bounds the post-dream drain (both waits
# go through _wait_for_queue_empty), and 0 would fire immediately.
# With DERIVER_WORKERS=4 the drains run 4-wide, so 10000s is headroom,
# not a target.
DERIVER_QUEUE_TIMEOUT_SECONDS = 10000


def _runner_cmd(module: str, *args: str) -> list[str]:
    return ["uv", "run", "python", "-m", f"tests.bench.{module}", *args]


def _runner_cmd_wrap(module: str, *args: str) -> list[str]:
    # 文言：本庫之 runner，不加 tests.bench. 之前綴。
    return ["uv", "run", "python", "-m", module, *args]


def runner_commands(alias: str, ctx: dict) -> dict[str, list[str]]:
    out = ctx["out_root"] / alias
    out.mkdir(parents=True, exist_ok=True)
    data = ctx["data_root"]
    n = _limit()

    cmds = {
        "longmem": _runner_cmd(
            "longmem",
            "--test-file", str(data / "longmem" / "longmemeval_oracle.json"),
            "--base-api-port", str(ctx["port"]),
            "--json-output", str(out / "longmem.json"),
            "--timeout", str(DERIVER_QUEUE_TIMEOUT_SECONDS),
        ),
        "locomo": _runner_cmd(
            "locomo",
            "--data-file", str(data / "locomo" / "locomo10.json"),
            "--base-api-port", str(ctx["port"]),
            "--json-output", str(out / "locomo.json"),
            "--timeout", str(DERIVER_QUEUE_TIMEOUT_SECONDS),
        ),
        "beam": _runner_cmd(
            "beam",
            "--context-length", "100K",
            "--base-api-port", str(ctx["port"]),
            "--json-output", str(out / "beam.json"),
            "--timeout", str(DERIVER_QUEUE_TIMEOUT_SECONDS),
        ),
        "oolong": _runner_cmd(
            "oolong",
            "--variant", "real",
            "--data-dir", str(data / "oolong-real"),
            "--base-api-port", str(ctx["port"]),
            "--json-output", str(out / "oolong.json"),
        ),
        # molecular/coverage are post-hoc trace evaluators (no honcho needed).
        # The alias is the JUDGE here (--model), scoring fixed gold-fact traces.
        "molecular": _runner_cmd(
            "molecular",
            "--traces", str(data / "traces" / "enron_traces.jsonl"),
            "--provider", "openai",
            "--model", alias,
            "--output-dir", str(out / "molecular"),
        ),
        "coverage": _runner_cmd(
            "coverage",
            "--traces", str(data / "traces" / "enron_traces.jsonl"),
            "--provider", "openai",
            "--model", alias,
            "--output-dir", str(out / "coverage"),
        ),
        # 文言：recall 階段（第一階）既活；經 Plexus /v1/decisions 判之，不用對話判官。
        "recall": _runner_cmd_wrap(
            "bench.run_recall",
            "--api-port", str(ctx["port"]),
            "--out", str(out / "recall.json"),
        ),
    }

    # per-runner limit flags (only the flags each runner accepts)
    if n:
        cmds["longmem"] += ["--test-count", n]
        cmds["locomo"] += ["--test-count", n, "--question-count", n]
        cmds["oolong"] += ["--max-examples", n]
        cmds["molecular"] += ["--limit", n]
        cmds["coverage"] += ["--limit", n]

    return cmds


# ---------------------------------------------------------------------------
# Harness lifecycle
# ---------------------------------------------------------------------------
def _port_busy(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def _harness_containers() -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-q", "--filter", "name=honcho_harness"],
        capture_output=True, text=True)
    return proc.stdout.split()


def _wait_ports_free(ports: list[int], timeout: int = 120) -> None:
    # 文言：前任未退而後任即起，必爭埠而壞庫；故待其盡釋而後行。
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not any(_port_busy(p) for p in ports):
            return
        time.sleep(2)
    busy = [p for p in ports if _port_busy(p)]
    raise TimeoutError(f"harness ports still busy after {timeout}s: {busy}")


def _wait_no_harness_containers(timeout: int = 120) -> None:
    # 文言：同名之器未除，後起者必認舊器為新，庫遂亡於拆建之間。
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _harness_containers():
            return
        time.sleep(2)
    stale = _harness_containers()
    if stale:
        subprocess.run(["docker", "rm", "-f", *stale], capture_output=True)
        time.sleep(2)
    if _harness_containers():
        raise TimeoutError(f"harness containers still present after {timeout}s: {stale}")


class Harness:
    """Launch + tear down the honcho stack for one alias."""

    def __init__(self, env: dict[str, str], port: int, alias: str = ""):
        self.env = env
        self.port = port
        self.alias = alias
        self.proc: subprocess.Popen | None = None
        # 文言：harness 之 stdout 不得為無人讀取之管道；滿則子進程阻塞於 pipe_write。
        self.log_path = ROOT / f"harness-{alias or port}.log"
        self._log_fh = None

    def start(self) -> None:
        mode = os.environ.get("HONCHOBENCH_START", "harness")
        if mode == "manual":
            # 文言：手動之庫既備，5433/6379 當忙；唯待接口之埠，勿待庫。
            _wait_ports_free([self.port], timeout=60)
        else:
            # 文言：殘器未除而起新棧，必沿舊名而認之；先清，後待埠空，方起。
            if _harness_containers():
                _wait_no_harness_containers(timeout=60)
            _wait_ports_free([5433, 6379, self.port], timeout=60)
        if mode == "manual":
            # Pre-provisioned DB; start API + deriver directly.
            subprocess.run(
                ["bash", str(ROOT / "start_honcho.sh")],
                cwd=ROOT, env=self.env, check=False,
            )
            self._wait_ready(timeout=120)
            return
        # harness.py: Docker Postgres/Redis + API + deriver, blocks in monitor.
        # 文言：輸出歸檔，勿用管道；否則緩衝既滿，deriver 滯於 pipe_write 而全棧不前。
        self._log_fh = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            ["uv", "run", "python", "tests/bench/harness.py",
             "--api-port", str(self.port)],
            cwd=VENDOR, env=self.env,
            stdout=self._log_fh, stderr=subprocess.STDOUT, text=True,
        )
        self._wait_ready(timeout=600)

    def _wait_ready(self, timeout: int) -> None:
        url = f"http://localhost:{self.port}/docs"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                try:
                    self._log_fh and self._log_fh.flush()
                    tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                except Exception:
                    tail = ""
                raise RuntimeError(f"harness exited early:\n{tail}")
            try:
                urllib.request.urlopen(url, timeout=2)
                return
            except Exception:
                time.sleep(3)
        raise TimeoutError(f"honcho not ready on :{self.port} within {timeout}s")

    def stop(self) -> None:
        mode = os.environ.get("HONCHOBENCH_START", "harness")
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        # manual mode teardown
        subprocess.run(["pkill", "-f", "uvicorn src.main:app"], capture_output=True)
        subprocess.run(["pkill", "-f", "python -m src.deriver"], capture_output=True)
        # 文言：拆棧未竟而返，則次別名起而爭之；待器盡除、埠盡釋，方返。
        # 手動之庫當留，勿待其埠；唯待接口之埠。
        try:
            if mode == "manual":
                _wait_ports_free([self.port], timeout=120)
            else:
                _wait_no_harness_containers(timeout=120)
                _wait_ports_free([5433, 6379, self.port], timeout=120)
        except TimeoutError as e:
            # 文言：拆棧之待不得奪整輪之果；記之，令次別名起時自驗。
            print(f"warning: harness teardown wait timed out: {e}", file=sys.stderr)
        # 文言：收檔，免得句柄洩漏。
        if self._log_fh:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def _run_cmd(cmd: list[str], env: dict[str, str], cwd: Path) -> dict:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return {
        "cmd": " ".join(cmd),
        "exit_code": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
    }


def benchmark_alias(alias: str, ctx: dict) -> dict:
    base_url, key_env = ctx["base_url"], ctx["api_key_env"]
    role_env = honcho_env_for_alias(alias, base_url=base_url, api_key_env=key_env)
    full_env = {
        **os.environ,
        **role_env,
        # beam.py reads BEAM_DATA_DIR (patched) instead of the hardcoded path
        # 文言：外設者尊之，以便單獨試。
        "BEAM_DATA_DIR": os.environ.get("BEAM_DATA_DIR") or str(ctx["data_root"] / "beam"),
    }
    # 文言：vendor 以徑行，需 src；判官之補丁需 bench（本庫）。二者皆自備，勿倚外殼。
    full_env["PYTHONPATH"] = f"{ROOT}:{VENDOR}"

    # harness copies tests/bench/.env into the project root — pre-render it.
    render_harness_dotenv(alias, base_url, key_env)

    out_dir: Path = ctx["out_root"] / alias
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {"alias": alias}
    harness = Harness(full_env, ctx["port"], alias)
    try:
        harness.start()
        result["start"] = "ok"
        runners = _parse_runners(
            os.environ.get("HONCHOBENCH_RUNNERS", "").strip()
            or "longmem,locomo,beam,oolong,recall")
        # 文言：molecular/coverage 者以受測者自評，非評系統；決策版闕之，待議。
        for name, cmd in runner_commands(alias, ctx).items():
            if name not in runners:
                print(f"  [{alias}] {name} skipped (filter)")
                continue
            print(f"  [{alias}] {name} ...", flush=True)
            result[name] = _run_cmd(cmd, full_env, VENDOR)
    except Exception as e:  # noqa: BLE001
        result["start"] = {"error": str(e)}
    finally:
        harness.stop()

    # persist per-alias raw result
    (out_dir / "raw.json").write_text(json.dumps(result, indent=2))
    return result


def gate_aliases(aliases: list[str]) -> list[str]:
    """Refuse paid aliases unless HONCHOBENCH_RUN_PAID=1 (cost guard)."""
    run_paid = os.environ.get("HONCHOBENCH_RUN_PAID", "0") == "1"
    free = os.environ.get("HONCHOBENCH_FREE_ALIAS", DEFAULT_FREE_ALIAS)
    if run_paid:
        return aliases
    allowed = [a for a in aliases if a == free]
    skipped = [a for a in aliases if a != free]
    if skipped:
        print(f"SKIPPING paid aliases (HONCHOBENCH_RUN_PAID=0): {skipped}")
    if not allowed:
        print(f"no free alias in list; nothing to run (free = {free})", file=sys.stderr)
        sys.exit(2)
    return allowed


def main() -> int:
    aliases = parse_aliases()
    if not aliases:
        print("HONCHOBENCH_ALIASES not set — nothing to benchmark.", file=sys.stderr)
        return 2
    aliases = gate_aliases(aliases)

    ctx = {
        "base_url": os.environ.get("HONCHOBENCH_BASE_URL", DEFAULT_BASE_URL),
        "api_key_env": os.environ.get("HONCHOBENCH_API_KEY_ENV", DEFAULT_API_KEY_ENV),
        "port": int(os.environ.get("HONCHOBENCH_PORT", DEFAULT_HONCHO_PORT)),
        "out_root": Path(os.environ.get("HONCHOBENCH_OUT", "reports")).resolve(),
        "data_root": ROOT / "data",
    }

    print(f"HonchoBench {datetime.now(timezone.utc).isoformat()} — aliases: {aliases}")

    results: dict[str, dict] = {}
    for alias in aliases:
        print(f"\n=== alias: {alias} ===")
        results[alias] = benchmark_alias(alias, ctx)

    write_results(results, ctx["out_root"])
    print(f"\nDone. Reports in {ctx['out_root']}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
