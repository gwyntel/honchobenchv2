"""Tests for bench.reports.count_skipped_verdicts — pinned against a
real beam JSON shape (review nit).

Beam's patched runner stores the skip flag once, on the question_result
itself (``"skipped": true, "score": null``); the judgment dict is NOT
nested inside the result. The recursive walker would double-count a
skip if a runner ever nested the judgment dict inside the result, so
this test pins the real shape: one skipped row counts exactly once.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.reports import count_skipped_verdicts  # noqa: E402


def _beam_json():
    """Shape the patched beam runner actually writes (see
    scripts/patch_honcho.py beam.py block): detailed_results of
    ConversationResults whose question_results carry skipped/score."""
    return {
        "metadata": {"context_length": "short"},
        "summary_statistics": {
            "total_conversations": 2,
            "total_questions": 3,
            "skipped_questions": 1,
            "overall_average_score": 0.75,
            "ability_averages": {"singlehop": 0.75},
        },
        "detailed_results": [
            {
                "conversation_id": "c1",
                "overall_score": 0.75,
                "ability_scores": {"singlehop": 0.75},
                "question_results": [
                    {
                        "question": "q1", "answer": "a1",
                        "actual_response": "r1", "memory_ability": "singlehop",
                        "rubric": ["n1"], "nugget_scores": [{"score": 1.0}],
                        "score": 0.75, "passed": True, "reasoning": "ok",
                        "skipped": False, "skip_reason": "",
                        "estimated_tokens": 100, "budget_tokens": 14248,
                    },
                    {
                        "question": "q2", "answer": "a2",
                        "actual_response": "r2", "memory_ability": "singlehop",
                        "rubric": ["n2"], "nugget_scores": None,
                        "score": None, "passed": False,
                        "reasoning": "judge skipped (over budget)",
                        "skipped": True,
                        "skip_reason": "judge state over budget",
                        "estimated_tokens": 20000, "budget_tokens": 14248,
                    },
                ],
            },
            {
                "conversation_id": "c2",
                "overall_score": None,
                "ability_scores": {},
                "question_results": [
                    {
                        "question": "q3", "answer": "a3",
                        "actual_response": "r3", "memory_ability": "multihop",
                        "rubric": ["n3"], "nugget_scores": None,
                        "score": None, "passed": False,
                        "reasoning": "judge skipped (over budget)",
                        "skipped": True,
                        "skip_reason": "judge state over budget",
                        "estimated_tokens": 30000, "budget_tokens": 14248,
                    },
                ],
            },
        ],
    }


class TestCountSkippedVerdicts(unittest.TestCase):
    def test_real_beam_json_counts_each_skip_once(self):
        self.assertEqual(count_skipped_verdicts(_beam_json()), 2)

    def test_no_skips_counts_zero(self):
        blob = _beam_json()
        for r in blob["detailed_results"]:
            for qr in r["question_results"]:
                qr["skipped"] = False
        self.assertEqual(count_skipped_verdicts(blob), 0)

    def test_longmem_style_nested_verdicts_count_once(self):
        # longmem/locomo verdicts nest the flag inside a judgment dict.
        blob = {"results": [
            {"judgment": {"passed": None, "skipped": True, "reasoning": "x"}},
            {"judgment": {"passed": True, "skipped": False}},
        ]}
        self.assertEqual(count_skipped_verdicts(blob), 1)


if __name__ == "__main__":
    unittest.main()
