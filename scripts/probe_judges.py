#!/usr/bin/env python3
"""Probe judge candidates with the bench's real judge shapes/token budgets."""
import json
import os
import urllib.request

BASE = "https://plexus.nebulosa-bass.ts.net/v1"
KEY = open(os.path.join(os.path.dirname(__file__), "..", ".bench_plexus_key")).read().strip()

CANDIDATES = [
    "openai/gpt-reserve",
    "openai/gpt-6.1-sol",
    "z-ai/glm-5.3-flash",
    "qwen/qwen3.8-27b",
    "llm.xs",
    "hermes.aux.goal_judge",
    "deepseek/deepseek-v4.1-flash",
]

SHORT = [
    {"role": "system", "content": "You are a strict grader. Reply with exactly (A) if the model answer matches the gold answer, or (B) if it does not. No other text."},
    {"role": "user", "content": "Question: Which company did Kenneth Lay work for?\nGold answer: Enron\nModel answer: Enron Corporation\nVerdict:"},
]

LONG = [
    {"role": "system", "content": "You are an evaluator scoring a memory-system answer against a gold answer. Reply with JSON: {\"correct\": true|false, \"reason\": \"...\"}."},
    {"role": "user", "content": "Gold answer: Kenneth Lay was the CEO of Enron until 2002.\nModel answer: Lay led Enron as CEO until stepping down in 2002.\nScore it."},
]


def call(model, messages, max_tokens):
    body = json.dumps({"model": model, "messages": messages,
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read())
    except Exception as e:
        detail = ""
        if hasattr(e, "read"):
            try:
                detail = e.read().decode()[:300]
            except Exception:
                pass
        return {"error": f"{type(e).__name__}: {e} {detail}"}
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = d.get("usage") or {}
    return {
        "model": d.get("model"),
        "finish": ch.get("finish_reason"),
        "content": (msg.get("content") or "")[:160],
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


print("== /v1/models ==")
req = urllib.request.Request(BASE + "/models", headers={"Authorization": "Bearer " + KEY})
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        print("models HTTP", r.status)
except Exception as e:
    print("models FAILED", type(e).__name__, e)

for m in CANDIDATES:
    s = call(m, SHORT, 10)
    l = call(m, LONG, 1024)
    print(f"\n-- {m}")
    print("  short(10):", json.dumps(s, ensure_ascii=False))
    print("  long(1024):", json.dumps(l, ensure_ascii=False))
