"""Unit tests for bench.decisions — the decision-model judge seam."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bench.decisions as bd


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status = payload, status
    def read(self):
        return json.dumps(self._payload).encode()


class TestNormalize(unittest.TestCase):
    def test_flat_answers(self):
        body = {"model": "clef", "answers": {
            "c": {"type": "score", "score": 2},
            "o": {"type": "noul", "noul": 0.93}}}
        self.assertEqual(bd._extract_answers(body),
                         {"c": {"type": "score", "score": 2},
                          "o": {"type": "noul", "noul": 0.93}})

    def test_result_wrapped_answers(self):
        body = {"result": {"model": "clef-flash", "answers": {"o": {"noul": 0.7}}}}
        self.assertEqual(bd._extract_answers(body), {"o": {"noul": 0.7}})

    def test_empty_answers_is_hard_fail(self):
        with self.assertRaises(bd.DecisionsJudgeError):
            bd._extract_answers({"model": "clef", "answers": {}})
        with self.assertRaises(bd.DecisionsJudgeError):
            bd._extract_answers({"result": {"answers": {}}})

class TestTrim(unittest.TestCase):
    def test_decisive_bands(self):
        self.assertEqual(bd._trim(0.05), 0.0)
        self.assertEqual(bd._trim(0.9), 1.0)
        self.assertAlmostEqual(bd._trim(0.55), 0.55)

class TestPYes(unittest.TestCase):
    def test_probability_key_and_trim(self):
        # Databricks-style providers rename the noul answer `probability`.
        self.assertEqual(bd._p_yes({"noul": 0.1}), 0.0)
        self.assertEqual(bd._p_yes({"probability": 0.85}), 0.85)

class TestClient(unittest.TestCase):
    def test_post_builds_body_and_reads_answers(self):
        calls = {}
        def fake_urlopen(req, timeout):
            calls["url"] = req.full_url
            calls["body"] = json.loads(req.data)
            calls["auth"] = req.headers["Authorization"]
            return FakeResponse({"model": "clef-flash-local", "usage": {"input_tokens": 40},
                                 "answers": {"ok": {"type": "noul", "noul": 0.95}}})
        bd._urlopen = fake_urlopen
        out = bd.ask({"q": 1}, {"ok": {"type": "noul", "instructions": "x",
                                       "criteria": {"true": "y", "false": "n"}}},
                     model="m1", base_url="https://g/v1", key="sk-test")
        self.assertEqual(out, {"ok": {"type": "noul", "noul": 0.95, "p_yes": 1.0}})
        self.assertEqual(calls["url"], "https://g/v1/decisions")
        self.assertEqual(calls["auth"], "Bearer sk-test")
        self.assertEqual(calls["body"]["model"], "m1")

    def test_retry_on_5xx_then_success(self):
        state = {"n": 0}
        class Boom(Exception):
            pass
        def fake_urlopen(req, timeout):
            state["n"] += 1
            if state["n"] < 3:
                err = OSError(); err.code = 503
                raise err
            return FakeResponse({"answers": {"ok": {"noul": 0.9}}})
        bd._urlopen = fake_urlopen
        out = bd.ask({}, {"ok": {"type": "noul", "instructions": "x"}}, model="m1",
                     base_url="https://g/v1", key="k")
        self.assertEqual(state["n"], 3)
        self.assertEqual(out["ok"]["p_yes"], 1.0)

    def test_no_retry_on_empty_answers(self):
        def fake_urlopen(req, timeout):
            return FakeResponse({"answers": {}})
        bd._urlopen = fake_urlopen
        with self.assertRaises(bd.DecisionsJudgeError):
            bd.ask({}, {"ok": {"type": "noul", "instructions": "x"}}, model="m1",
                   base_url="https://g/v1", key="k")


class TestRecallAdapter(unittest.TestCase):
    def test_levels_converted_and_probability_from_noul(self):
        captured = {}
        def fake_ask(state, questions, **kw):
            captured.update(state=state, questions=questions)
            return {"covers_fact": {"type": "score", "score": 2},
                    "overclaims": {"type": "noul", "noul": 0.07}}
        bd._ask_sync = fake_ask
        out = bd.judge_fn_recall({"conclusion": {"content": "x"},
                                   "fact": {"text": "y"}}, None)
        self.assertEqual(out, {"covers_fact": {"score": 2.0},
                               "overclaims": {"probability": 0.0}})
        qs = captured["questions"]
        self.assertIn("criteria", qs["covers_fact"])   # levels → criteria on the wire
        self.assertEqual(len(qs["covers_fact"]["criteria"]), 3)
        self.assertEqual(qs["overclaims"]["criteria"]["true"],
                         "The conclusion adds a claim of its own beyond the fact.")

    def test_score_out_of_range_raises(self):
        bd._ask_sync = lambda s, q, **kw: {"covers_fact": {"score": 5},
                                           "overclaims": {"noul": 0.1}}
        with self.assertRaises(bd.DecisionsJudgeError):
            bd.judge_fn_recall({"conclusion": {"content": "x"}, "fact": {"text": "y"}}, None)


class TestJudgeAdapters(unittest.TestCase):
    def test_contains_pass(self):
        bd._ask_sync = lambda s, q, **kw: {"contains_answer": {"noul": 0.95}}
        v = bd._run(bd.judge_contains(question="q", expected="e", actual="a"))
        self.assertEqual((v["passed"], v["reasoning"]), (True, "noul=0.95"))

    def test_sufficiency_fail(self):
        bd._ask_sync = lambda s, q, **kw: {"sufficient": {"noul": 0.6}}
        v = bd._run(bd.judge_sufficiency(question="q", expected="e", actual="a", evidence=None))
        self.assertFalse(v["passed"])

    def test_nuggets_batch_one_request(self):
        calls = []
        def fake_ask(state, questions, **kw):
            calls.append(questions)
            return {f"nugget_{i}": {"score": 2 - (i % 2)} for i in range(2)}
        bd._ask_sync = fake_ask
        v = bd._run(bd.judge_nuggets(response="r", rubric=["a", "b"]))
        self.assertEqual([n["score"] for n in v["nugget_scores"]], [1.0, 0.5])
        self.assertEqual(len(calls), 1)     # rule 2: one request per state
        self.assertEqual(v["overall_score"], 0.75)

    def test_event_order_membership_and_pairs(self):
        def fake_ask(state, questions, **kw):
            out = {}
            for label in questions:
                if label.startswith("mentions_"):
                    out[label] = {"noul": 0.9}      # everything mentioned
                else:
                    i, j = label.split("before_")[1].split("_")
                    out[label] = {"noul": 1.0 if int(i) < int(j) else 0.0}
            return out
        bd._ask_sync = fake_ask
        ev = bd._run(bd.extract_event_order(response="r", expected_events=["b", "a", "c"]))
        self.assertEqual(ev, ["b", "a", "c"])


class TestTypedFailures(unittest.TestCase):
    """Review #1 findings 4–6: malformed judge answers fail typed, never raw."""

    def test_non_dict_payload_is_typed(self):
        for bad in ([{"answers": {}}], "answers", None, 42):
            with self.assertRaises(bd.DecisionsJudgeError):
                bd._extract_answers(bad)

    def test_score_answer_missing_score_is_typed(self):
        def fake_urlopen(req, timeout):
            return FakeResponse({"answers": {"s": {"type": "score"}}})
        bd._urlopen = fake_urlopen
        with self.assertRaises(bd.DecisionsJudgeError):
            bd.ask({}, {"s": {"type": "score", "criteria": ["a", "b", "c"]}},
                   model="m1", base_url="https://g/v1", key="k")

    def test_score_answer_not_a_number_is_typed(self):
        def fake_urlopen(req, timeout):
            return FakeResponse({"answers": {"s": {"type": "score", "score": "high"}}})
        bd._urlopen = fake_urlopen
        with self.assertRaises(bd.DecisionsJudgeError):
            bd.ask({}, {"s": {"type": "score", "criteria": ["a", "b", "c"]}},
                   model="m1", base_url="https://g/v1", key="k")

    def test_score_answer_not_an_object_is_typed(self):
        def fake_urlopen(req, timeout):
            return FakeResponse({"answers": {"s": "two"}})
        bd._urlopen = fake_urlopen
        with self.assertRaises(bd.DecisionsJudgeError):
            bd.ask({}, {"s": {"type": "score", "criteria": ["a", "b", "c"]}},
                   model="m1", base_url="https://g/v1", key="k")

    def test_recall_covers_missing_score_is_typed(self):
        bd._ask_sync = lambda s, q, **kw: {"covers_fact": {"type": "score"},
                                           "overclaims": {"noul": 0.1}}
        with self.assertRaises(bd.DecisionsJudgeError):
            bd.judge_fn_recall({"conclusion": {"content": "x"}, "fact": {"text": "y"}}, None)

    def test_empty_rubric_scores_zero_without_a_request(self):
        def boom(state, questions, **kw):
            raise AssertionError("empty rubric must not POST")
        bd._ask_sync = boom
        v = bd._run(bd.judge_nuggets(response="r", rubric=[]))
        self.assertEqual(v, {"nugget_scores": [], "overall_score": 0.0,
                             "overall_reasoning": "empty rubric — nothing to score"})


if __name__ == "__main__":
    unittest.main()
