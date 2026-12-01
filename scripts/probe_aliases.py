#!/usr/bin/env python3
"""Cheap pre-run smoke: one small completion per bench alias.

Verifies the bench key reaches each alias, routing resolves, and the model
actually returns content. Does NOT exercise the harness.
"""
import json
import os
import sys
import urllib.request

BASE = os.environ.get("LLM_OPENAI_COMPATIBLE_BASE_URL", "https://plexus.nebulosa-bass.ts.net/v1")
KEY = open(os.path.join(os.path.dirname(__file__), "..", ".bench_plexus_key")).read().strip()
ALIASES = os.environ.get("SMOKE_ALIASES", "honcho-bench-A,honcho-bench-B,honcho-bench-C").split(",")


def call(model, max_tokens=256):
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer in one short sentence."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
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
        return {"ok": False, "error": f"{type(e).__name__}: {e} {detail}"}
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = d.get("usage") or {}
    content = (msg.get("content") or "")
    return {
        "ok": bool(content.strip()),
        "served_model": d.get("model"),
        "finish": ch.get("finish_reason"),
        "content": content[:120],
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


fails = 0
for alias in ALIASES:
    res = call(alias.strip())
    print(alias.strip(), json.dumps(res, ensure_ascii=False))
    if not res.get("ok"):
        fails += 1
print(f"\n{len(ALIASES) - fails}/{len(ALIASES)} aliases returned content")
sys.exit(1 if fails else 0)
