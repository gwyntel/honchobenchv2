"""Unit tests for bench.budget — clef-style token budgeting, no live calls."""
import os
import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bench.budget as B  # noqa: E402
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

    def test_default_cap_is_clef_state_cap_14248(self):
        # Review item #4: CLEF_STATE_TOKEN_CAP used to be dead code while
        # check_budget enforced 16,128. It is now the enforced default.
        self.assertEqual(DEFAULT_MAX_INPUT_TOKENS, 14248)
        self.assertEqual(B.CLEF_STATE_TOKEN_CAP, 14248)
        self.assertEqual(max_input_tokens(), 14248)

    def test_check_budget_reports_tokenizer_profile(self):
        out = check_budget({"a": "b"}, {"q": {"instructions": "i"}},
                           judge="test", counter=lambda t: 1,
                           model="cloudflare/clef-flash")
        self.assertEqual(out["tokenizer_profile"], "clef")
        self.assertEqual(out["model"], "cloudflare/clef-flash")


class TestFallback(unittest.TestCase):
    def setUp(self):
        for var in ("HONCHOBENCH_CLEF_TOKENIZER_JSON",
                    "HONCHOBENCH_RUNE_TOKENIZER_JSON"):
            os.environ.pop(var, None)
        B._TOKENIZERS.clear()
        B._WARNED.clear()

    def tearDown(self):
        for var in ("HONCHOBENCH_CLEF_TOKENIZER_JSON",
                    "HONCHOBENCH_RUNE_TOKENIZER_JSON"):
            os.environ.pop(var, None)
        B._TOKENIZERS.clear()
        B._WARNED.clear()

    def test_fallback_counts_non_ascii_at_one_char_per_token(self):
        # Review item #8: CJK/emoji run ~1 char/token — plain chars/4
        # would undercount them 4x and let over-budget states through.
        n, exact = count_tokens("你好世界" * 2)  # 8 CJK chars
        self.assertEqual(n, 8)
        self.assertFalse(exact)
        # mixed: 40 ASCII chars -> 10, plus 10 CJK chars -> 10
        n, _ = count_tokens("a" * 40 + "你" * 10)
        self.assertEqual(n, 20)

    def test_fallback_warns_once_when_tokenizer_unset(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            count_tokens("hello")
            count_tokens("hello again")
        self.assertEqual(len(w), 1)
        self.assertIn("HONCHOBENCH_CLEF_TOKENIZER_JSON", str(w[0].message))

    def test_unloadable_configured_tokenizer_warns_louder(self):
        os.environ["HONCHOBENCH_CLEF_TOKENIZER_JSON"] = "/nonexistent/tok.json"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            n, exact = count_tokens("hello")
        self.assertFalse(exact)
        self.assertEqual(len(w), 1)
        self.assertIn("UNLOADABLE", str(w[0].message))
        self.assertIn("/nonexistent/tok.json", str(w[0].message))


class TestPerModelTokenizer(unittest.TestCase):
    """The budget gate must count with the tokenizer of the model serving
    the row: clef-flash -> Qwen3.5, Rune -> Gemma 4. A single tokenizer
    for both is wrong."""

    def setUp(self):
        for var in ("HONCHOBENCH_CLEF_TOKENIZER_JSON",
                    "HONCHOBENCH_RUNE_TOKENIZER_JSON"):
            os.environ.pop(var, None)
        B._TOKENIZERS.clear()
        B._WARNED.clear()
        self._orig_modules_tokenizers = sys.modules.get("tokenizers")

    def tearDown(self):
        for var in ("HONCHOBENCH_CLEF_TOKENIZER_JSON",
                    "HONCHOBENCH_RUNE_TOKENIZER_JSON"):
            os.environ.pop(var, None)
        B._TOKENIZERS.clear()
        B._WARNED.clear()
        if self._orig_modules_tokenizers is None:
            sys.modules.pop("tokenizers", None)
        else:
            sys.modules["tokenizers"] = self._orig_modules_tokenizers

    def _install_fake_tokenizers(self):
        """Fake `tokenizers` module: the file path decides the count, so
        the test proves selection picks the right file per model."""
        import types

        seen = {}

        class FakeTok:
            def __init__(self, path):
                self.path = path

            def encode(self, text):
                # clef file counts len//3, rune file counts len//2
                n = len(text) // (2 if "rune" in self.path else 3)
                return types.SimpleNamespace(ids=list(range(n)))

        class FakeTokenizer:
            @staticmethod
            def from_file(path):
                seen[path] = seen.get(path, 0) + 1
                return FakeTok(path)

        mod = types.ModuleType("tokenizers")
        mod.Tokenizer = FakeTokenizer
        sys.modules["tokenizers"] = mod
        os.environ["HONCHOBENCH_CLEF_TOKENIZER_JSON"] = "/fake/clef-tok.json"
        os.environ["HONCHOBENCH_RUNE_TOKENIZER_JSON"] = "/fake/rune-tok.json"
        return seen

    def test_clef_row_uses_clef_tokenizer(self):
        seen = self._install_fake_tokenizers()
        n, exact = count_tokens("x" * 30, model="cloudflare/clef-flash")
        self.assertTrue(exact)
        self.assertEqual(n, 10)  # 30 // 3 — the clef file's rate
        self.assertIn("/fake/clef-tok.json", seen)
        self.assertNotIn("/fake/rune-tok.json", seen)

    def test_rune_row_uses_rune_tokenizer(self):
        seen = self._install_fake_tokenizers()
        n, exact = count_tokens("x" * 30, model="Surogate/Rune-26B-A4B")
        self.assertTrue(exact)
        self.assertEqual(n, 15)  # 30 // 2 — the rune file's rate
        self.assertIn("/fake/rune-tok.json", seen)
        self.assertNotIn("/fake/clef-tok.json", seen)

    def test_rune_estimate_multiplies_state_per_question(self):
        # With a fixed counter, only the template formula differs:
        # clef: state once + 57 + 79/q; rune: state once PER question
        # + 48/q, no base.
        counter = lambda t: 10
        clef_total, _ = estimate_server_tokens(
            {"s": 1}, {"a": {"instructions": "i"}, "b": {"instructions": "i"}},
            counter=counter, model="cloudflare/clef-flash")
        rune_total, _ = estimate_server_tokens(
            {"s": 1}, {"a": {"instructions": "i"}, "b": {"instructions": "i"}},
            counter=counter, model="Surogate/Rune-26B-A4B")
        self.assertEqual(clef_total, 10 + 20 + 57 + 79 * 2)   # 245
        self.assertEqual(rune_total, 2 * 10 + 20 + 0 + 48 * 2)  # 136

    def test_unknown_model_warns_and_approximates_with_clef(self):
        self._install_fake_tokenizers()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            n, exact = count_tokens("x" * 30, model="some-other/model")
        self.assertTrue(exact)
        self.assertEqual(n, 10)  # clef approximation
        self.assertTrue(any("unknown judge model" in str(x.message) for x in w))


# Real tokenizer files, when present on this machine (the documented
# home of both files — see hidden_files/clef_tokenizer.py and
# rune_tokenizer.py). Skipped wherever they are absent.
_CLEF_TOK = Path.home() / ("workspace/goals/honcho-judging-box/hidden_files"
                           "/tokenizer-clef/tokenizer.json")
_RUNE_TOK = Path.home() / ("workspace/goals/honcho-judging-box/hidden_files"
                           "/tokenizer/tokenizer.json")
try:
    import importlib.util
    _HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
except Exception:
    _HAS_TOKENIZERS = False
_REAL_TOKS = _HAS_TOKENIZERS and _CLEF_TOK.exists() and _RUNE_TOK.exists()


@unittest.skipUnless(_REAL_TOKS, "real clef + rune tokenizer.json files "
                                 "and the tokenizers package are required")
class TestRealTokenizers(unittest.TestCase):
    """End-to-end with the genuine files: clef rows count in Qwen3.5,
    Rune rows in Gemma 4, and the two tokenizers disagree on real text
    — proving selection matters (not just that two env vars exist)."""

    CODE_SAMPLE = "def foo(x):\n    return x * 2 + 1\n" * 10

    def setUp(self):
        B._TOKENIZERS.clear()
        B._WARNED.clear()
        os.environ["HONCHOBENCH_CLEF_TOKENIZER_JSON"] = str(_CLEF_TOK)
        os.environ["HONCHOBENCH_RUNE_TOKENIZER_JSON"] = str(_RUNE_TOK)

    def tearDown(self):
        B._TOKENIZERS.clear()
        B._WARNED.clear()
        os.environ.pop("HONCHOBENCH_CLEF_TOKENIZER_JSON", None)
        os.environ.pop("HONCHOBENCH_RUNE_TOKENIZER_JSON", None)

    def test_tokenizers_disagree_on_real_text(self):
        clef_n, clef_exact = count_tokens(self.CODE_SAMPLE,
                                          model="cloudflare/clef-flash")
        rune_n, rune_exact = count_tokens(self.CODE_SAMPLE,
                                          model="Surogate/Rune-26B-A4B")
        self.assertTrue(clef_exact)
        self.assertTrue(rune_exact)
        # Measured 2026-12-01 with the genuine files: 150 vs 160.
        self.assertEqual(clef_n, 150)
        self.assertEqual(rune_n, 160)
        self.assertNotEqual(clef_n, rune_n)

    def test_rune_row_never_uses_clef_tokenizer(self):
        # A second, independent sample: emoji tokenizes far denser in
        # Gemma (50) than in Qwen3.5 (120) — a wrong-tokenizer budget
        # would be off by more than 2x here.
        clef_n, _ = count_tokens("🎉🎊✨💎🚀" * 10, model="cloudflare/clef-flash")
        rune_n, _ = count_tokens("🎉🎊✨💎🚀" * 10, model="Surogate/Rune-26B-A4B")
        self.assertEqual(clef_n, 120)
        self.assertEqual(rune_n, 50)


if __name__ == "__main__":
    unittest.main()
