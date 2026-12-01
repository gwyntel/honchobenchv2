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
            calls.append((state, questions))
            return {"responsive": {"noul": 1.0},
                    **{f"nugget_{i}": {"score": 2 - (i % 2)} for i in range(2)}}
        bd._ask_sync = fake_ask
        v = bd._run(bd.judge_nuggets(response="r", rubric=["a", "b"], question="q"))
        self.assertEqual([n["score"] for n in v["nugget_scores"]], [1.0, 0.5])
        self.assertEqual(len(calls), 1)     # rule 2: one request per state
        self.assertEqual(v["overall_score"], 0.75)
        self.assertTrue(v["responsive"])
        # clef-style: the state carries the question (was dropped in v1)
        self.assertEqual(calls[0][0]["question"], "q")
        self.assertIn("responsive", calls[0][1])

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
        ev = bd._run(bd.extract_event_order(response="r", expected_events=["b", "a", "c"], question="q"))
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
        v = bd._run(bd.judge_nuggets(response="r", rubric=[], question="q"))
        self.assertEqual(v["overall_score"], 0.0)
        self.assertIsNone(v["responsive"])


class TestClefStyleState(unittest.TestCase):
    """The review's context gaps, as state assertions (not just wire format).

    The old suite stubbed _ask_sync with canned answers and never checked
    WHAT state the judge was handed — so the dropped beam question, the
    unwired locomo evidence, and the ungrounded recall overclaims all
    passed green. These tests pin the state.
    """

    def test_nuggets_state_carries_question(self):
        captured = {}
        def fake_ask(state, questions, **kw):
            captured.update(state=state, questions=questions)
            return {"responsive": {"noul": 1.0}, "nugget_0": {"score": 2}}
        bd._ask_sync = fake_ask
        bd._run(bd.judge_nuggets(response="r", rubric=["n"], question="the q"))
        self.assertEqual(captured["state"]["question"], "the q")
        self.assertEqual(captured["state"]["response"], "r")
        self.assertIn("responsive", captured["questions"])

    def test_locomo_instructions_name_evidence_context(self):
        captured = {}
        def fake_ask(state, questions, **kw):
            captured.update(state=state, questions=questions)
            return {"sufficient": {"noul": 0.95}}
        bd._ask_sync = fake_ask
        bd._run(bd.judge_sufficiency(
            question="q", expected="e", actual="a",
            evidence="turn 4: the cat is orange"))
        self.assertEqual(captured["state"]["evidence_context"],
                         "turn 4: the cat is orange")
        self.assertIn("evidence_context",
                      captured["questions"]["sufficient"]["instructions"])
        self.assertNotIn("Judging only from `response`",
                         captured["questions"]["sufficient"]["instructions"])

    def test_event_order_state_carries_question(self):
        captured = {}
        def fake_ask(state, questions, **kw):
            captured.update(state=state, questions=questions)
            return {label: {"noul": 0.9} for label in questions}
        bd._ask_sync = fake_ask
        bd._run(bd.extract_event_order(response="r", expected_events=["e1"], question="q"))
        self.assertEqual(captured["state"]["question"], "q")

    def test_judge_label_reaches_ask(self):
        captured = {}
        def fake_ask(state, questions, **kw):
            captured.update(kw)
            return {"contains_answer": {"noul": 0.95}}
        bd._ask_sync = fake_ask
        bd._run(bd.judge_contains(question="q", expected="e", actual="a"))
        self.assertEqual(captured["judge"], "longmem")


class TestResponsivenessGate(unittest.TestCase):
    """The upstream beam gate lives in code: unresponsive => all nuggets 0.0."""

    def test_non_responsive_zeroes_every_nugget(self):
        def fake_ask(state, questions, **kw):
            # model scores the nugget 2/2 but says the response is off-topic
            return {"responsive": {"noul": 0.0}, "nugget_0": {"score": 2}}
        bd._ask_sync = fake_ask
        v = bd._run(bd.judge_nuggets(response="r", rubric=["n"], question="q"))
        self.assertFalse(v["responsive"])
        self.assertEqual(v["overall_score"], 0.0)
        self.assertEqual([n["score"] for n in v["nugget_scores"]], [0.0])

    def test_responsive_scores_normally(self):
        def fake_ask(state, questions, **kw):
            return {"responsive": {"noul": 1.0}, "nugget_0": {"score": 2}}
        bd._ask_sync = fake_ask
        v = bd._run(bd.judge_nuggets(response="r", rubric=["n"], question="q"))
        self.assertTrue(v["responsive"])
        self.assertEqual(v["overall_score"], 1.0)


# Hand-labeled golden rows for the nugget judge. The labels are fixed by
# hand, not derived from the code: a wiring regression (dropped question,
# dropped gate) must fail here. Row C is the trap — the model scores the
# nugget 2/2 while saying the response is off-topic, and the gate must
# still zero it.
GOLDEN_NUGGETS = [
    ("What is the capital of France?",
     "Paris is the capital of France.",
     ["states the capital is Paris"],
     {"responsive": {"noul": 1.0}, "nugget_0": {"score": 2}},
     1.0, True),
    ("What is the capital of France?",
     "The Eiffel Tower is in Paris.",
     ["states the capital is Paris"],
     {"responsive": {"noul": 1.0}, "nugget_0": {"score": 0}},
     0.0, True),
    ("What is the capital of France?",
     "Berlin is the capital of Germany.",
     ["states the capital is Paris"],
     {"responsive": {"noul": 0.0}, "nugget_0": {"score": 2}},
     0.0, False),
]


def _labeled_ask(rows):
    """Stub _ask_sync from the golden table (keyed by response text)."""
    by_response = {r[1]: r[3] for r in rows}
    def fake_ask(state, questions, **kw):
        return dict(by_response[state["response"]])
    return fake_ask


def _yesman_ask(state, questions, **kw):
    """A judge that answers yes / max to everything."""
    out = {}
    for label, q in questions.items():
        out[label] = {"score": 2} if q.get("type") == "score" else {"noul": 1.0}
    return out


class TestGoldenRows(unittest.TestCase):
    def test_golden_rows_match_hand_labels(self):
        bd._ask_sync = _labeled_ask(GOLDEN_NUGGETS)
        for question, response, rubric, _, expected, expected_resp in GOLDEN_NUGGETS:
            v = bd._run(bd.judge_nuggets(response=response, rubric=rubric,
                                         question=question))
            self.assertEqual(v["overall_score"], expected, response)
            self.assertEqual(v["responsive"], expected_resp, response)

    def test_golden_rows_catch_a_yesman(self):
        """A yes-to-everything judge must disagree with the labels somewhere.

        If this test ever goes green for the yes-man (i.e. it agrees with
        every label), the golden set has lost its discriminating power and
        a broken judge would pass the suite silently.
        """
        bd._ask_sync = _yesman_ask
        mismatches = 0
        for question, response, rubric, _, expected, _ in GOLDEN_NUGGETS:
            v = bd._run(bd.judge_nuggets(response=response, rubric=rubric,
                                         question=question))
            if v["overall_score"] != expected:
                mismatches += 1
        self.assertGreaterEqual(mismatches, 1,
                                "golden rows cannot catch a yes-man judge")


class TestBudgetGate(unittest.TestCase):
    def test_over_budget_never_posts(self):
        def boom(req, timeout):
            raise AssertionError("over-budget state must not POST")
        bd._urlopen = boom
        with self.assertRaises(bd.JudgeSkipped):
            bd.ask({"big": "x" * 100000},
                   {"q": {"type": "noul", "instructions": "i"}},
                   model="m1", base_url="https://g/v1", key="k", judge="test")

    def test_under_budget_posts(self):
        calls = {}
        def fake_urlopen(req, timeout):
            calls["n"] = calls.get("n", 0) + 1
            return FakeResponse({"answers": {"ok": {"noul": 0.95}}})
        bd._urlopen = fake_urlopen
        out = bd.ask({"q": 1}, {"ok": {"type": "noul", "instructions": "x"}},
                     model="m1", base_url="https://g/v1", key="k", judge="test")
        self.assertEqual(calls["n"], 1)
        self.assertEqual(out["ok"]["p_yes"], 1.0)


if __name__ == "__main__":
    unittest.main()
