"""Unit tests for bench.budget — clef-style token budgeting, no live calls."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.budget import (  # noqa: E402
    DEFAULT_MAX_INPUT_TOKENS,
    JudgeSkipped,
    check_budget,
    count_tokens,
    estimate_server_tokens,
    max_input_tokens,
)


class TestCountTokens(unittest.TestCase):
    def test_fallback_is_chars_over_four(self):
        n, exact = count_tokens("x" * 400)
        self.assertEqual(n, 100)
        self.assertFalse(exact)  # no real tokenizer configured in tests

    def test_injected_counter_wins_and_is_exact(self):
        n, exact = count_tokens("anything", counter=lambda t: 7)
        self.assertEqual((n, exact), (7, True))


class TestServerEstimate(unittest.TestCase):
    def test_template_is_57_plus_79_per_question(self):
        # state {} -> 2 chars -> 1 token; question instructions "i" -> 1 token.
        total, _ = estimate_server_tokens(
            {}, {"q": {"type": "noul", "instructions": "i"}},
            counter=lambda t: max(1, len(t) // 4))
        # state 1 + question 1 + 57 + 79*1
        self.assertEqual(total, 1 + 1 + 57 + 79)

    def test_two_questions_add_79_each(self):
        one, _ = estimate_server_tokens(
            {}, {"a": {"type": "noul", "instructions": "i"}}, counter=lambda t: 1)
        two, _ = estimate_server_tokens(
            {}, {"a": {"type": "noul", "instructions": "i"},
                 "b": {"type": "noul", "instructions": "i"}}, counter=lambda t: 1)
        # second question: 1 token of instructions + 79 template tokens
        self.assertEqual(two - one, 80)


class TestCheckBudget(unittest.TestCase):
    def test_under_budget_returns_accounting(self):
        out = check_budget({"a": "b"}, {"q": {"instructions": "i"}},
                           judge="test", counter=lambda t: 1)
        self.assertEqual(out["budget_tokens"], DEFAULT_MAX_INPUT_TOKENS)
        self.assertLessEqual(out["estimated_tokens"], DEFAULT_MAX_INPUT_TOKENS)

    def test_over_budget_raises_skipped_with_accounting(self):
        with self.assertRaises(JudgeSkipped) as cm:
            check_budget({"a": "b"}, {"q": {"instructions": "i"}},
                         judge="beam-nuggets", counter=lambda t: 10 ** 6)
        e = cm.exception
        self.assertEqual(e.judge, "beam-nuggets")
        self.assertGreater(e.estimated_tokens, e.budget_tokens)
        self.assertEqual(e.budget_tokens, DEFAULT_MAX_INPUT_TOKENS)

    def test_explicit_budget_wins_over_default(self):
        with self.assertRaises(JudgeSkipped):
            check_budget({"a": "b"}, {"q": {"instructions": "i"}},
                         judge="test", counter=lambda t: 100, budget=50)

    def test_max_input_tokens_env_override(self):
        import os
        os.environ["HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS"] = "500"
        try:
            self.assertEqual(max_input_tokens(), 500)
        finally:
            del os.environ["HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS"]
        self.assertEqual(max_input_tokens(), DEFAULT_MAX_INPUT_TOKENS)


if __name__ == "__main__":
    unittest.main()
