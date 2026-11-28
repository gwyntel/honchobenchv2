#!/usr/bin/env python3
"""Probe Plexus /v1/decisions with the recall scorer's exact question shapes."""
import json
import os
import time
import urllib.request

BASE = "https://plexus.nebulosa-bass.ts.net/v1"
KEY = open(os.path.join(os.path.dirname(__file__), "..", ".bench_plexus_key")).read().strip()

STATE = {
    "conclusion": {"content": "Kenneth Lay was the CEO of Enron until 2002."},
    "fact": {"text": "Kenneth Lay served as CEO of Enron."},
}
QUESTIONS = {
    "covers_fact": {
        "type": "score",
        "instructions": (
            "Does `conclusion.content` state the fact in `fact.text`? Judge only what the "
            "conclusion says. A rephrased fact still counts if it keeps the core claim, "
            "names, numbers, and conditions."
        ),
        "criteria": [
            "The conclusion does not state the fact at all.",
            "The conclusion states the core of the fact but leaves out a key part: a name, "
            "a number, a condition, or a qualifier the fact includes.",
            "The conclusion states the fact fully, possibly rephrased.",
        ],
    },
    "overclaims": {
        "type": "noul",
        "instructions": (
            "Does `conclusion.content` claim something that the fact and its cited source "
            "messages do not support? Answer yes only if the conclusion adds a claim of its own."
        ),
        "criteria": {
            "true": "The conclusion adds a claim beyond what the fact supports.",
            "false": "The conclusion stays within what the fact supports.",
        },
    },
}


def probe(model):
    body = json.dumps({"model": model, "state": STATE, "questions": QUESTIONS}).encode()
    req = urllib.request.Request(
        BASE + "/decisions", data=body,
        headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read())
        return {"ok": True, "ms": int((time.time() - t0) * 1000), "body": d}
    except Exception as e:
        detail = ""
        if hasattr(e, "read"):
            try:
                detail = e.read().decode()[:400]
            except Exception:
                pass
        return {"ok": False, "ms": int((time.time() - t0) * 1000),
                "error": f"{type(e).__name__}: {e}", "detail": detail}


for m in ("clef-flash-local", "cloudflare/clef-flash", "clef-flash-notebooks"):
    print(f"\n===== {m}")
    print(json.dumps(probe(m), ensure_ascii=False)[:1200])
