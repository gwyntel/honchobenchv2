"""Token budgeting for decision-model judges — clef-style, never truncate.

The clef judge pipeline budgets every judge state in the judge model's
REAL tokenizer and terminal-skips over-context rows (a ``skip`` outcome,
counted in the report) instead of letting the backend silently truncate
the state. This module is the bench's copy of that discipline.

Measured facts (``hidden_files/clef_tokenizer.py``, verified live 2026-11-30):
- clef-flash is ``Jundot/clef-flash-oQ4e`` (qwen3_5, 248,044 vocab). Its OWN
  ``tokenizer.json`` is the authoritative counter; the public Qwen3-8B
  tokenizer disagrees by 2.5% on real text and 7% on repetitive text.
- The server's ``usage.input_tokens`` for a SystemOne call is exactly::

      count_tokens(state) + count_tokens(all question instructions)
      + 57 + 79 * n_questions

  (state counts once; the template is 57 base + 79 framing tokens per
  question). Verified exactly on states from 15 to 13,786 tokens.
- The hard wall is 16,384 server input tokens: states above it pin at
  16,384 — silent end-truncation, not an error. The clef router budgets
  the STATE to <= 14,248 real tokens (14,248 + the 14-question envelope
  ~2,008 lands just under the wall).

Budget rule here (one number, on the estimated SERVER input tokens):
``HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS`` (default 16,128 = 16,384 - 256
safety margin). A judge state whose estimated server input exceeds it is
never POSTed: :func:`check_budget` raises :class:`JudgeSkipped` and the
caller records a terminal skip. This is deliberately stricter than the
clef router's 14,248 state-token cap in one way (it counts the question
envelope too) and looser in another (a 1-question bench judge may send a
larger state than clef's 14-question set allows) — the binding constraint
is the same wall, and the skip is what makes either cap honest. If
Gwyneth wants the stricter 14,248 state-token cap to match clef exactly,
that is a one-line constant change.

Counting: with ``HONCHOBENCH_CLEF_TOKENIZER_JSON`` pointing at the real
``tokenizer.json`` (fetch from HF ``Jundot/clef-flash-oQ4e``) and the
``tokenizers`` package importable, counts are exact. Otherwise the
fallback is ``ceil(chars / 4)`` — conservative for clef (measured 4.76
chars/token on real trace text), so the fallback over-estimates and skips
early rather than late. Every estimate reports whether it was exact.
"""
from __future__ import annotations

import json
import math
import os

# 文言：墻十六三八四，留二百五十六為餘；越墻者跳過，勿使後端默裁。
SERVER_WALL_TOKENS = 16384
SAFETY_MARGIN_TOKENS = 256
DEFAULT_MAX_INPUT_TOKENS = SERVER_WALL_TOKENS - SAFETY_MARGIN_TOKENS
# clef router's state-token cap, kept as a named constant for the day the
# bench wants to match clef exactly (see module docstring).
CLEF_STATE_TOKEN_CAP = 14248
# Measured clef server template: 57 base + 79 framing tokens per question.
TEMPLATE_BASE_TOKENS = 57
TEMPLATE_PER_QUESTION_TOKENS = 79

_TOKENIZER = False  # False = not attempted yet; None = unavailable; else callable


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


def _load_tokenizer():
    """Return a text->int counter from the real clef tokenizer, or None.

    Lazy, cached, offline after setup: ``HONCHOBENCH_CLEF_TOKENIZER_JSON``
    must point at ``tokenizer.json`` from ``Jundot/clef-flash-oQ4e`` and the
    ``tokenizers`` package must be importable. Anything missing -> None
    (the chars/4 fallback applies).
    """
    global _TOKENIZER
    if _TOKENIZER is not False:
        return _TOKENIZER
    path = os.environ.get("HONCHOBENCH_CLEF_TOKENIZER_JSON", "").strip()
    if not path:
        _TOKENIZER = None
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
        tok = Tokenizer.from_file(path)
    except Exception:
        _TOKENIZER = None
        return None

    def counter(text: str) -> int:
        return len(tok.encode(text).ids)

    _TOKENIZER = counter
    return counter


def count_tokens(text: str, counter=None) -> tuple[int, bool]:
    """Count tokens in ``text``. Returns (tokens, exact).

    ``counter`` (a text->int callable, e.g. a test double) wins; else the
    real clef tokenizer when configured; else the conservative chars/4
    fallback (exact=False).
    """
    if counter is not None:
        return counter(text), True
    real = _load_tokenizer()
    if real is not None:
        return real(text), True
    return max(1, math.ceil(len(text) / 4)), False


def _question_text(question: dict) -> str:
    parts = [str(question.get("instructions", ""))]
    for key in ("criteria", "levels"):
        crit = question.get(key)
        if isinstance(crit, dict):
            parts.extend(str(v) for v in crit.values())
        elif isinstance(crit, list):
            parts.extend(str(v) for v in crit)
    return "\n".join(p for p in parts if p)


def estimate_server_tokens(state: dict, questions: dict, counter=None) -> tuple[int, bool]:
    """Estimate what the server will report as ``usage.input_tokens``.

    state (JSON-serialized, as sent on the wire) + all question text +
    the measured 57 + 79/question template. Returns (tokens, exact) —
    exact only when the real tokenizer counted every part.
    """
    state_text = json.dumps(state, ensure_ascii=False, sort_keys=True)
    state_tokens, state_exact = count_tokens(state_text, counter)
    q_tokens, q_exact = 0, True
    for q in questions.values():
        n, exact = count_tokens(_question_text(q), counter)
        q_tokens += n
        q_exact = q_exact and exact
    total = (state_tokens + q_tokens + TEMPLATE_BASE_TOKENS
             + TEMPLATE_PER_QUESTION_TOKENS * len(questions))
    return total, (state_exact and q_exact)


def max_input_tokens() -> int:
    """Budget cap from env (default 16,128)."""
    raw = os.environ.get("HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_MAX_INPUT_TOKENS


def check_budget(state: dict, questions: dict, judge: str,
                 counter=None, budget: int | None = None) -> dict:
    """Raise :class:`JudgeSkipped` if the state is over budget; else return accounting.

    Returns ``{"estimated_tokens", "budget_tokens", "exact"}`` so callers
    can log the measurement even on the pass path. Never truncates.
    """
    cap = budget if budget is not None else max_input_tokens()
    estimated, exact = estimate_server_tokens(state, questions, counter)
    if estimated > cap:
        raise JudgeSkipped(judge, estimated, cap)
    return {"estimated_tokens": estimated, "budget_tokens": cap, "exact": exact}
