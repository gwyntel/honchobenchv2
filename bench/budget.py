"""Token budgeting for decision-model judges — clef-style, never truncate.

The clef judge pipeline budgets every judge state in the judge model's
REAL tokenizer and terminal-skips over-context rows (a ``skip`` outcome,
counted in the report) instead of letting the backend silently truncate
the state. This module is the bench's copy of that discipline.

One tokenizer per judge-model family — a single tokenizer for both is
wrong. The tokenizer AND the server accounting formula both come from
the family serving the row:

- clef-flash (``Jundot/clef-flash-oQ4e``, model_type qwen3_5, 248,044
  vocab): its OWN ``tokenizer.json`` is the authoritative counter. The
  public Qwen3-8B tokenizer was WRONG (disagrees by 2.5% on real trace
  text, 7% on repetitive text) and must never be substituted. Server
  ``usage.input_tokens`` is exactly ``count(state) +
  count(all question instructions) + 57 + 79 * n_questions`` (state
  counts once). Verified exactly on states from 15 to 13,786 tokens.
- Rune (``Surogate/Rune-26B-A4B``, Gemma 4 based): the Gemma 4
  tokenizer from ``mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit``
  (262,144 vocab) — same Gemma 4 tokenizer as Rune's base. Server
  ``usage.input_tokens`` is exactly ``n_questions * count(state) +
  count(all question instructions) + 48 * n_questions`` (the server
  materialises the state once per question). Verified live 2026-11-30.

The two tokenizers disagree on real text (e.g. a code sample counts 150
clef vs 160 Gemma; emoji 120 vs 50), and the formulas diverge with
question count — so :func:`check_budget` picks the profile from the
judge model serving the row (``decisions.ask`` resolves the model
first, then budgets). If a profile's tokenizer file is missing or
unloadable, the row is budgeted on the conservative chars fallback AND
a one-time warning is emitted — never silently on the wrong tokenizer.

Budget rule (one number, on the estimated SERVER input tokens):
``HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS`` (default 14,248 =
``CLEF_STATE_TOKEN_CAP`` — the clef router's state cap, now the
enforced default). For clef, 14,248 + the 14-question envelope (~2,008)
lands just under the 16,384 server wall; for Rune the same number is
stricter than the wall needs (Rune's server has no 16k wall — its usage
grows with the question count) but safe. A judge state whose estimated
server input exceeds the cap is never POSTed: :func:`check_budget`
raises :class:`JudgeSkipped` and the caller records a terminal skip.

Counting: with the per-model ``HONCHOBENCH_<FAMILY>_TOKENIZER_JSON``
env var pointing at the real ``tokenizer.json`` and the ``tokenizers``
package importable, counts are exact. Otherwise the fallback counts
ASCII at ``ceil(chars / 4)`` (measured 4.76 chars/token on real trace
text) and every non-ASCII char as a full token — CJK and emoji run
~1 char/token, so plain chars/4 would undercount them and an
over-budget state could slip through to the server wall. The fallback
over-estimates by design (skips early, never late) and reports
``exact=False``. The bench python always has the ``tokenizers`` package:
``scripts/launch.sh`` sources ``scripts/ensure_bench_python.sh`` first,
which uses ``$HONCHOBENCH_PYTHON`` if set, else a repo-local ``.venv``
(bootstrapped from ``requirements.txt``), and fails hard if no python
with ``tokenizers`` is available — a real run never silently budgets on
the fallback. Manual runs outside ``launch.sh`` need the package
installed in their python, or the same ``HONCHOBENCH_PYTHON`` override.
"""
from __future__ import annotations

import json
import math
import os
import warnings

# 文言：墻十六三八四；越墻者跳過，勿使後端默裁。
SERVER_WALL_TOKENS = 16384
SAFETY_MARGIN_TOKENS = 256
# clef router's state-token cap — now the ENFORCED default cap on
# estimated server input tokens (see check_budget). The constant used to
# be dead code while check_budget enforced 16,128; wiring it in is the
# fix for review item #4 (PR #2).
CLEF_STATE_TOKEN_CAP = 14248
DEFAULT_MAX_INPUT_TOKENS = CLEF_STATE_TOKEN_CAP
# Measured clef server template: 57 base + 79 framing tokens per question.
TEMPLATE_BASE_TOKENS = 57
TEMPLATE_PER_QUESTION_TOKENS = 79

# One profile per judge-model family (see module docstring). The
# tokenizer env var, the tokenizer's provenance, and the server
# accounting formula all come from the family. ``state_per_question``
# is the number of times the server materialises the state per
# question (None = once per question, i.e. the question count).
JUDGE_PROFILES = {
    "clef": {
        "tokenizer_env": "HONCHOBENCH_CLEF_TOKENIZER_JSON",
        "tokenizer_source": (
            "Jundot/clef-flash-oQ4e tokenizer.json (qwen3_5, 248,044 "
            "vocab) — the served model's OWN tokenizer. NOT the public "
            "Qwen/Qwen3-8B tokenizer (151,669 vocab)."),
        "state_per_question": 1,
        "template_base": 57,
        "template_per_question": 79,
    },
    "rune": {
        "tokenizer_env": "HONCHOBENCH_RUNE_TOKENIZER_JSON",
        "tokenizer_source": (
            "mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit tokenizer.json "
            "(Gemma 4, 262,144 vocab) — same Gemma 4 tokenizer as Rune's "
            "base (Surogate/Rune-26B-A4B)."),
        "state_per_question": None,  # = n_questions
        "template_base": 0,
        "template_per_question": 48,
    },
}

# profile -> counter callable, or None when the real tokenizer is
# unavailable (fallback applies). ``False``-style sentinel not needed:
# absence from the dict means "not attempted yet".
_TOKENIZERS: dict[str, object] = {}
_WARNED: set[str] = set()


class JudgeSkipped(RuntimeError):
    """A judge row terminal-skipped: its state is over the token budget.

    Not an error and never a silent 0 — callers record this as a ``skip``
    outcome (counted in the report) and move on. Attributes carry the
    accounting the report needs.
    """

    def __init__(self, judge: str, estimated_tokens: int, budget_tokens: int,
                 reason: str = ""):
        self.judge = judge
        self.estimated_tokens = estimated_tokens
        self.budget_tokens = budget_tokens
        self.reason = reason or (
            f"judge state over budget: {estimated_tokens} estimated server "
            f"input tokens > {budget_tokens} max ({judge})")
        super().__init__(self.reason)


def _warn_once(key: str, message: str) -> None:
    """Emit a UserWarning once per process per key (tokenizer fallback)."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(message, UserWarning, stacklevel=3)


def profile_for_model(model: str | None) -> str:
    """Pick the tokenizer profile for the judge model serving the row.

    Substring match on the model/alias name: ``rune`` -> Gemma 4,
    ``clef`` -> Qwen3.5. Anything else budgets with the clef profile as
    an approximation and warns once — never silently on a guessed
    tokenizer.
    """
    m = (model or "").lower()
    if "rune" in m:
        return "rune"
    if "clef" in m:
        return "clef"
    if m:
        _warn_once(
            f"unknown-model:{model}",
            f"bench.budget: unknown judge model {model!r} — no per-model "
            "tokenizer profile; budgeting with the clef tokenizer as an "
            "approximation. Set HONCHOBENCH_CLEF_TOKENIZER_JSON / "
            "HONCHOBENCH_RUNE_TOKENIZER_JSON to the real tokenizer.json "
            "files for exact counts.")
    return "clef"


def _load_tokenizer(profile: str):
    """Return a text->int counter from the profile's real tokenizer, or None.

    Lazy, cached per profile, offline after setup: the profile's
    ``HONCHOBENCH_<FAMILY>_TOKENIZER_JSON`` env var must point at the
    real ``tokenizer.json`` and the ``tokenizers`` package must be
    importable. Anything missing -> None (the conservative chars
    fallback applies) plus a one-time warning — louder when the env var
    IS set but the file is unloadable, since that is a misconfiguration
    that would silently degrade every budget decision.
    """
    if profile in _TOKENIZERS:
        return _TOKENIZERS[profile]
    spec = JUDGE_PROFILES[profile]
    env_var = spec["tokenizer_env"]
    path = os.environ.get(env_var, "").strip()
    counter = None
    if not path:
        _warn_once(
            f"tokenizer:{profile}:unset",
            f"bench.budget: {env_var} is not set — budgeting {profile} "
            "judge states on the chars fallback (exact=False). Set it to "
            f"the {spec['tokenizer_source']} for exact counts.")
    else:
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
            tok = Tokenizer.from_file(path)

            def counter(text: str, _tok=tok) -> int:
                return len(_tok.encode(text).ids)

        except Exception as e:
            _warn_once(
                f"tokenizer:{profile}:unloadable",
                f"bench.budget: {env_var}={path} is set but UNLOADABLE "
                f"({e}) — budgeting {profile} judge states on the chars "
                "fallback (exact=False). Fix the path or install the "
                "'tokenizers' package; the fallback is conservative, not "
                "exact, and every budget decision is degraded until this "
                "is fixed.")
    _TOKENIZERS[profile] = counter
    return counter


def _fallback_tokens(text: str) -> int:
    """Conservative chars-based token estimate (exact=False).

    ASCII runs ~4-5 chars/token (measured 4.76 on real trace text), but
    non-ASCII scripts (CJK, emoji, …) run ~1 char/token — plain chars/4
    would undercount them by up to 4x and let an over-budget state slip
    through to the server wall. Count every non-ASCII char as a full
    token; the estimate over-shoots by design (skips early, never late).
    """
    n_ascii = sum(1 for ch in text if ord(ch) < 128)
    n_non_ascii = len(text) - n_ascii
    return max(1, math.ceil(n_ascii / 4 + n_non_ascii))


def count_tokens(text: str, counter=None, model: str | None = None) -> tuple[int, bool]:
    """Count tokens in ``text``. Returns (tokens, exact).

    ``counter`` (a text->int callable, e.g. a test double) wins; else the
    real tokenizer for the judge model serving the row (see
    :func:`profile_for_model`); else the conservative chars fallback
    (exact=False).
    """
    if counter is not None:
        return counter(text), True
    profile = profile_for_model(model)
    real = _load_tokenizer(profile)
    if real is not None:
        return real(text), True
    return _fallback_tokens(text), False


def _question_text(question: dict) -> str:
    parts = [str(question.get("instructions", ""))]
    for key in ("criteria", "levels"):
        crit = question.get(key)
        if isinstance(crit, dict):
            parts.extend(str(v) for v in crit.values())
        elif isinstance(crit, list):
            parts.extend(str(v) for v in crit)
    return "\n".join(p for p in parts if p)


def estimate_server_tokens(state: dict, questions: dict, counter=None,
                           model: str | None = None) -> tuple[int, bool]:
    """Estimate what the server will report as ``usage.input_tokens``.

    state (JSON-serialized, as sent on the wire) + all question text +
    the serving model's measured template. Returns (tokens, exact) —
    exact only when the real tokenizer counted every part. The formula
    is per-model: clef counts the state once (57 + 79/question), Rune
    materialises the state once per question (48/question, no base).
    """
    profile = JUDGE_PROFILES[profile_for_model(model)]
    state_text = json.dumps(state, ensure_ascii=False, sort_keys=True)
    state_tokens, state_exact = count_tokens(state_text, counter, model=model)
    q_tokens, q_exact = 0, True
    for q in questions.values():
        n, exact = count_tokens(_question_text(q), counter, model=model)
        q_tokens += n
        q_exact = q_exact and exact
    n_q = len(questions)
    per_q = profile["state_per_question"]
    state_total = state_tokens * (n_q if per_q is None else per_q)
    total = (state_total + q_tokens + profile["template_base"]
             + profile["template_per_question"] * n_q)
    return total, (state_exact and q_exact)


def max_input_tokens() -> int:
    """Budget cap from env (default 14,248)."""
    raw = os.environ.get("HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_MAX_INPUT_TOKENS


def check_budget(state: dict, questions: dict, judge: str,
                 counter=None, budget: int | None = None,
                 model: str | None = None) -> dict:
    """Raise :class:`JudgeSkipped` if the state is over budget; else return accounting.

    Returns ``{"estimated_tokens", "budget_tokens", "exact", "model",
    "tokenizer_profile"}`` so callers can log the measurement even on
    the pass path. Never truncates. The cap is on estimated SERVER input
    tokens (default 14,248, the clef router's state cap, wired in per
    review item #4) and the estimate uses the tokenizer + server formula
    of the model serving the row.
    """
    cap = budget if budget is not None else max_input_tokens()
    estimated, exact = estimate_server_tokens(state, questions, counter, model=model)
    if estimated > cap:
        raise JudgeSkipped(judge, estimated, cap)
    return {"estimated_tokens": estimated, "budget_tokens": cap, "exact": exact,
            "model": model, "tokenizer_profile": profile_for_model(model)}
