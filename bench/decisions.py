"""Decision-model judges for HonchoBench (System One via Plexus /v1/decisions).

No chat LLM is used for judging anywhere in this bench. One request per
state carries every question for that state (skill rule 2); noul is P(yes)
(skill primitive table); empty answers are a hard failure, never a 0-score.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

# 文言：閾值聚此，勿散。
PASS_YES = 0.5            # noul P(yes) > this -> yes-style verdict
DECISIVE_YES = 1.0        # 文言：唯決斷之「是」為通過；居中者，疑也。
TRIM_LOW, TRIM_HIGH = 0.2, 0.8
RETRIES, BACKOFF_S = 3, 2.0
NUGGET_LEVELS = [
    "The response contradicts the nugget or does not address it.",
    "The response addresses the nugget but omits a required element.",
    "The response fully satisfies the nugget.",
]

DEFAULT_MODEL = "cloudflare/clef-flash"
DEFAULT_BASE_URL = "https://plexus.nebulosa-bass.ts.net/v1"


class DecisionsJudgeError(RuntimeError):
    pass


def _urlopen(req, timeout):        # monkeypatch seam for tests
    return urllib.request.urlopen(req, timeout=timeout)


def _trim(p: float) -> float:
    if p < TRIM_LOW:
        return 0.0
    if p > TRIM_HIGH:
        return 1.0
    return p


def _raw_p(answer: dict) -> float:
    """文言：原文之機率，不裁；驗其界。"""
    raw = answer.get("noul", answer.get("probability"))
    if raw is None or isinstance(raw, bool):
        raise DecisionsJudgeError(f"no probability in answer: {answer!r}")
    p = float(raw)
    if not 0.0 <= p <= 1.0:
        raise DecisionsJudgeError(f"probability out of range: {p}")
    return p


def _p_yes(answer: dict) -> float:
    """文言：noul 者裁以決斷之帶；probability 者本其源，不裁。"""
    if answer.get("noul") is not None:
        return _trim(_raw_p({"noul": answer["noul"]}))
    return _raw_p({"probability": answer.get("probability")})


def _yes(answer: dict) -> bool:
    """文言：決斷之「是」乃通過；疑者不與。"""
    return _p_yes(answer) >= DECISIVE_YES


def _extract_answers(body: dict) -> dict:
    if not isinstance(body, dict):
        raise DecisionsJudgeError(f"non-dict decisions payload: {body!r}")
    if isinstance(body.get("result"), dict):
        body = body["result"]
    answers = body.get("answers") or {}
    if not isinstance(answers, dict) or not answers:
        raise DecisionsJudgeError(
            f"empty or missing answers — judging contract failed: {body!r}")
    return answers


def ask(state: dict, questions: dict[str, dict], model: str | None = None,
        base_url: str | None = None, key: str | None = None) -> dict:
    """POST /v1/decisions once; return answers keyed by question label.

    Adds `p_yes` to every noul answer and validates score answers against
    their criteria length. Retries transport errors only — never empties.
    """
    model = model or os.environ.get("HONCHOBENCH_DECISION_MODEL", DEFAULT_MODEL)
    base_url = (base_url or os.environ.get("HONCHOBENCH_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
    key = key or os.environ.get("PLEXUS_API_KEY", "")
    body = json.dumps({"model": model, "state": state, "questions": questions}).encode()
    payload: Any = None
    last: Exception | None = None
    for attempt in range(RETRIES):
        req = urllib.request.Request(
            base_url + "/decisions", data=body, method="POST",
            headers={"Authorization": "Bearer " + key,
                     "Content-Type": "application/json"})
        try:
            # 文言：勿用 with；測試之偽響應無上下文之器。
            resp = _urlopen(req, timeout=180)
            try:
                payload = json.loads(resp.read())
            finally:
                closer = getattr(resp, "close", None)
                if closer:
                    closer()
            break
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise DecisionsJudgeError(f"decisions {e.code}: {e.read()[:400]!r}") from e
            last = e
        except Exception as e:                       # timeouts, resets
            last = e
        if attempt + 1 < RETRIES:
            time.sleep(BACKOFF_S * (attempt + 1))
    else:
        raise DecisionsJudgeError(f"decisions transport failed after {RETRIES}: {last}")
    answers = _extract_answers(payload)
    out = {}
    for label, answer in answers.items():
        if not isinstance(answer, dict):
            raise DecisionsJudgeError(f"answer for {label} is not an object: {answer!r}")
        q = questions.get(label, {})
        if q.get("type") == "noul":
            out[label] = dict(answer, p_yes=_p_yes(answer))
        elif q.get("type") == "score":
            n_levels = len(q.get("criteria", [])) or 10
            raw = answer.get("score")
            if raw is None or isinstance(raw, bool):
                raise DecisionsJudgeError(
                    f"score answer for {label} missing 'score': {answer!r}")
            try:
                score = float(raw)
            except (TypeError, ValueError):
                raise DecisionsJudgeError(
                    f"score answer for {label} not a number: {answer!r}") from None
            if not 0.0 <= score <= n_levels - 1:
                raise DecisionsJudgeError(f"score {label} out of range: {score}")
            out[label] = dict(answer, score=score)
        else:
            out[label] = answer
    return out


def _ask_sync(state, questions, **kw):               # test seam, real = ask()
    # 文言：判官皆同步 HTTP，於 async 中直呼必塞事件循環；呼者皆順序 await，
    # 故為遲延非錯。若欲並行，先移線程，勿直 gather。
    return ask(state, questions, **kw)


# --------------------------------------------------------------------------- #
# Recall (Stage 1): judge_fn for bench/scoring/recall.py                      #
# --------------------------------------------------------------------------- #
from bench.scoring.recall import RECALL_QUESTIONS     # noqa: E402

# 文言：noul 之問須二面俱陳，勿使模型自補。
OVERCLAIM_CRITERIA = {
    "true": "The conclusion adds a claim of its own beyond the fact.",
    "false": "The conclusion stays within what the fact supports.",
}


def _wire_questions(questions: dict | None = None) -> dict:
    """RECALL_QUESTIONS stores score levels under `levels`; the wire wants `criteria`."""
    wire = {}
    for label, q in (questions or RECALL_QUESTIONS).items():
        q = dict(q)
        if "levels" in q:
            q["criteria"] = q.pop("levels")
        if q["type"] == "noul":
            q.setdefault("criteria", dict(OVERCLAIM_CRITERIA))
        wire[label] = q
    return wire


def judge_fn_recall(state, questions):
    """Adapter matching recall.py's contract: score 0..2, probability 0..1."""
    answers = _ask_sync(state, _wire_questions(questions))
    if "covers_fact" not in answers or "overclaims" not in answers:
        raise DecisionsJudgeError(f"recall judge missing labels: {sorted(answers)}")
    covers, over = answers["covers_fact"], answers["overclaims"]
    if not isinstance(covers, dict) or not isinstance(over, dict):
        raise DecisionsJudgeError(
            f"recall judge answers not objects: {covers!r} / {over!r}")
    raw = covers.get("score")
    if raw is None or isinstance(raw, bool):
        raise DecisionsJudgeError(f"covers_fact score missing: {covers!r}")
    try:
        score = float(raw)
    except (TypeError, ValueError):
        raise DecisionsJudgeError(f"covers_fact score not a number: {covers!r}") from None
    if not 0.0 <= score <= 2.0:
        raise DecisionsJudgeError(f"covers_fact score out of range: {score}")
    return {
        "covers_fact": {"score": score},
        "overclaims": {"probability": _p_yes(over)},   # noul IS P(yes overclaim)
    }


# --------------------------------------------------------------------------- #
# longmem: verdict = does the response convey the expected answer             #
# --------------------------------------------------------------------------- #
async def judge_contains(question: str, expected: str, actual: str) -> dict:
    state = {"question": question, "expected_answer": expected, "response": actual}
    questions = {
        "contains_answer": {
            "type": "noul",
            "instructions": (
                "Does `response` answer `question` with the substance of "
                "`expected_answer`? Extra wording in the response is fine. "
                "Answer yes only if the response states what `expected_answer` "
                "states, not merely something true about the topic."
            ),
            "criteria": {
                "true": "The response states the substance of `expected_answer`.",
                "false": "The response omits, contradicts, or does not state it.",
            },
        },
    }
    answers = _ask_sync(state, questions)
    answer = answers["contains_answer"]
    return {"passed": _yes(answer), "reasoning": f"noul={_raw_p(answer)}"}


# --------------------------------------------------------------------------- #
# locomo: sufficiency verdict                                                 #
# --------------------------------------------------------------------------- #
async def judge_sufficiency(question: str, expected: str, actual: str,
                            evidence: str | None) -> dict:
    state = {"question": question, "expected_answer": expected,
             "response": actual, "evidence_context": evidence or ""}
    questions = {
        "sufficient": {
            "type": "noul",
            "instructions": (
                "Judging only from `response`: is it sufficient to answer "
                "`question` as `expected_answer` requires? Lenient about extra "
                "context; strict about missing or contradicting content."
            ),
            "criteria": {
                "true": "`response` addresses `question` with the needed substance.",
                "false": "`response` lacks needed substance or is off-topic.",
            },
        },
    }
    answers = _ask_sync(state, questions)
    answer = answers["sufficient"]
    passed = _yes(answer)
    return {"passed": passed, "reasoning": f"noul={_raw_p(answer)}",
            "arguments_for_sufficient": "sufficient" if passed else "",
            "arguments_for_insufficient": "" if passed else "insufficient"}


# --------------------------------------------------------------------------- #
# beam: rubric nuggets (one request per response) + event order               #
# --------------------------------------------------------------------------- #
async def judge_nuggets(response: str, rubric: list[str]) -> dict:
    if not rubric:
        # 文言：無題則無問可發；零分而返，勿使空表觸四百。
        return {"nugget_scores": [], "overall_score": 0.0,
                "overall_reasoning": "empty rubric — nothing to score"}
    state = {"response": response, "rubric": rubric}
    questions = {
        f"nugget_{i}": {
            "type": "score",
            "instructions": (
                f"Judging only from `response`: does it satisfy rubric nugget "
                f"«{nugget}»? Pick the level that names the response's situation."
            ),
            "criteria": NUGGET_LEVELS,
        }
        for i, nugget in enumerate(rubric)
    }
    answers = _ask_sync(state, questions)
    scores = []
    for i in range(len(rubric)):
        a = answers.get(f"nugget_{i}")
        if a is None:
            raise DecisionsJudgeError(f"nugget_{i} missing from answers")
        raw = float(a["score"])
        if not 0.0 <= raw <= len(NUGGET_LEVELS) - 1:
            raise DecisionsJudgeError(f"nugget_{i} score out of range: {raw}")
        scores.append(raw / (len(NUGGET_LEVELS) - 1))   # → 0 / 0.5 / 1
    return {
        "nugget_scores": [
            {"nugget_index": i + 1, "score": s,
             "reasoning": f"score={s}"} for i, s in enumerate(scores)],
        "overall_score": sum(scores) / len(scores) if scores else 0.0,
        "overall_reasoning": "decision-model nugget scoring (v2)",
    }


def _order_by_wins(events: list[str], pairwise: dict[tuple[str, str], float]) -> list[str]:
    # 文言：Copeland 勝數遇循環（甲勝乙、乙勝丙、丙勝甲）則與多數未必合；
    # 此時序以輸入序決之，非多數一致之序，聊可接受。
    wins = {e: 0.0 for e in events}
    for (a, b), p in pairwise.items():
        if p > PASS_YES:
            wins[a] += 1
        elif p < 1 - PASS_YES:
            wins[b] += 1
    return sorted(events, key=lambda e: (-wins[e], events.index(e)))


async def extract_event_order(response: str, expected_events: list[str]) -> list[str]:
    """Membership noul per event + pairwise 'before' noul, ONE request. Order in code."""
    questions: dict[str, dict] = {}
    for i, ev in enumerate(expected_events):
        questions[f"mentions_{i}"] = {
            "type": "noul",
            "instructions": (
                f"Does `response` state the event «{ev}»? Answer yes if the event "
                "is mentioned in any wording; no if it is absent."
            ),
            "criteria": {
                "true": f"`response` states the event «{ev}».",
                "false": f"`response` does not state the event «{ev}».",
            },
        }
    for i, a in enumerate(expected_events):
        for j, b in enumerate(expected_events):
            if i >= j:
                continue
            questions[f"before_{i}_{j}"] = {
                "type": "noul",
                "instructions": (
                    f"In the order that `response` presents them: does it state "
                    f"the event «{a}» before it states the event «{b}»? If only "
                    "one is stated, answer no."
                ),
                "criteria": {
                    "true": f"«{a}» is stated before «{b}» in `response`.",
                    "false": f"«{b}» is stated first, or either one is absent.",
                },
            }
    answers = _ask_sync({"response": response}, questions)
    # 文言：缺答即敗，勿以零充。
    mentioned = []
    for i, ev in enumerate(expected_events):
        answer = answers.get(f"mentions_{i}")
        if answer is None:
            raise DecisionsJudgeError(f"mentions_{i} missing from answers")
        if _p_yes(answer) > PASS_YES:
            mentioned.append(ev)
    pairwise = {}
    for i, a in enumerate(expected_events):
        for j, b in enumerate(expected_events):
            if i >= j or a not in mentioned or b not in mentioned:
                continue
            answer = answers.get(f"before_{i}_{j}")
            if answer is None:
                raise DecisionsJudgeError(f"before_{i}_{j} missing from answers")
            pairwise[(a, b)] = _p_yes(answer)
    return _order_by_wins(mentioned, pairwise)


def _run(coro):                                    # tiny sync runner for tests
    import asyncio
    return asyncio.run(coro)
