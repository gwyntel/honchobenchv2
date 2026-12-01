"""Recall stage: ingest labeled conversations into the live honcho, pull
conclusions, and score them against labels.json explicit_facts using the
decision-model judge (Stage 1 scorer, wired live).

Usage: python -m bench.run_recall --api-port 8000 --out reports/<alias>/recall.json
Env:  HONCHOBENCH_LIMIT (max conversations), PLEXUS_API_KEY (judge key)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.decisions import judge_fn_recall            # noqa: E402
from bench.scoring import recall as R                   # noqa: E402


def req(base, method, path, body=None):
    r = urllib.request.Request(
        base + path, data=json.dumps(body).encode() if body is not None else None,
        method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as resp:
        raw = resp.read().decode()
        return json.loads(raw) if raw else None


def _create_or_exists(base, method, path, body=None):
    """POST a workspace/peer/session; tolerate 409 (already exists on re-run).

    文言：重跑而物已在，四百零九非錯，容之；然重發之信將重附，
    故欲精確重跑，仍以新庫為上。
    """
    try:
        return req(base, method, path, body)
    except urllib.error.HTTPError as e:
        if e.code == 409:
            return None
        raise


def _slug(s: str) -> str:
    """Peer ids must match ^[a-zA-Z0-9_-]+$ — slug both sides before comparing."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", s).strip("_")


def ingest_and_collect(base, convo, ws):
    target = _slug(convo["target_peer"])
    obs = "observer_agent"
    _create_or_exists(base, "POST", "/workspaces", {"id": ws, "metadata": {"bench": "enron-recall"}})
    _create_or_exists(base, "POST", f"/workspaces/{ws}/peers", {"id": obs, "metadata": {"role": "observer"}})
    _create_or_exists(base, "POST", f"/workspaces/{ws}/peers", {"id": target, "metadata": {}})
    _create_or_exists(base, "POST", f"/workspaces/{ws}/sessions",
        {"id": convo["conversation_id"],
         "peers": {target: {}, obs: {"observe_others": True}}})
    t0 = datetime(2001, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
    msgs = [{"peer_id": target if _slug(m["sender"]) == target else obs,
             "content": m["text"],
             "created_at": (t0 + timedelta(minutes=30 * i)).isoformat()}
            for i, m in enumerate(convo["messages"])]
    for i in range(0, len(msgs), 100):
        req(base, "POST", f"/workspaces/{ws}/sessions/{convo['conversation_id']}/messages",
            {"messages": msgs[i:i + 100]})
    for _ in range(600):                      # 文言：候隊清，至二十分。
        qs = req(base, "GET", f"/workspaces/{ws}/queue/status") or {}
        if not (isinstance(qs, dict) and qs.get("pending_work_units")):
            break
        time.sleep(2)
    else:
        raise TimeoutError(f"deriver queue did not drain for {ws}")
    concl = req(base, "POST", f"/workspaces/{ws}/conclusions/list",
                {"filters": {"observer_id": obs, "observed_id": target}})
    return concl


def resolve_source_text(base, ws, convo, concl):
    """Attach cited source message TEXT to each conclusion (clef-style grounding).

    The ``overclaims`` question asks about the fact AND the conclusion's
    cited source messages, so the judge must see the message text, not
    bare ids. Honcho's message list lives at POST
    ``/workspaces/{ws}/sessions/{cid}/messages/list`` (SDK route
    ``messages_list``). Resolution is best-effort: any failure leaves the
    conclusions untouched and returns False, so the report can flag the
    grounding gap instead of judging ungrounded. Attaches to the ORIGINAL
    conclusion dicts — ``score_conversation`` normalizes from these, and
    ``normalize_conclusions`` now preserves ``source_messages``.
    """
    try:
        raw = req(base, "POST",
                  f"/workspaces/{ws}/sessions/{convo['conversation_id']}/messages/list",
                  {"filters": {}})
    except Exception:
        return False
    if isinstance(raw, dict):
        raw = raw.get("messages") or raw.get("items") or []
    if not isinstance(raw, list):
        return False
    by_id = {}
    for m in raw:
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        text = m.get("content", m.get("text", ""))
        if mid and isinstance(text, str):
            by_id[mid] = text
    if not by_id:
        return False
    items = (concl.get("conclusions") or concl.get("items") or []
             if isinstance(concl, dict) else concl)
    if not isinstance(items, list):
        return False
    resolved_any = False
    for orig in items:
        if not isinstance(orig, dict):
            continue
        texts = [{"id": mid, "text": by_id[mid]}
                 for mid in (orig.get("source_message_ids") or [])
                 if mid in by_id]
        orig["source_messages"] = texts
        resolved_any = resolved_any or bool(texts)
    return resolved_any


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-port", type=int, default=8000)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.api_port}/v3"

    dataset = json.load(open(ROOT / "data/dataset/conversations.json"))
    labels = R.load_labels(ROOT / "data/dataset/labels.json")
    limit = int(os.environ.get("HONCHOBENCH_LIMIT", "0") or 0)
    convos = [c for c in dataset if c["conversation_id"] in labels]
    if limit:
        convos = convos[:limit]

    per_convo = []
    for c in convos:
        cid = c["conversation_id"]
        print(f"  recall: ingesting {cid} ({len(c['messages'])} msgs)", flush=True)
        concl = ingest_and_collect(base, c, f"recall_{cid}")
        n_concl = len(R.normalize_conclusions(concl))
        # 文言：先言所得結論之數，免得空集無聲。
        print(f"    collected {n_concl} conclusions", flush=True)
        # 文言：引文須見原文，勿使判官憑號斷言；解不出則記之。
        resolved = resolve_source_text(base, f"recall_{cid}", c, concl)
        if not resolved:
            print("    warning: could not resolve cited source message text "
                  "(overclaims falls back to conclusion-vs-fact)", flush=True)
        scored = R.score_conversation(
            cid, labels[cid]["explicit_facts"], concl, judge_fn_recall)
        scored["source_text_missing"] = not resolved
        per_convo.append(scored)
        print(f"    {per_convo[-1]['covered']} covered / "
              f"{per_convo[-1]['partial']} partial / "
              f"{per_convo[-1]['missing']} missing "
              f"(facts={per_convo[-1]['n_facts']})", flush=True)

    rollup = R.score_alias(per_convo)
    rollup["judge_model"] = os.environ.get(
        "HONCHOBENCH_DECISION_MODEL", "cloudflare/clef-flash")
    rollup["source_text_missing"] = [
        c["conversation_id"] for c in per_convo if c.get("source_text_missing")]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rollup, indent=2))
    (out.parent / "RECALL.md").write_text(R.render_md(rollup))
    print(f"  recall: recall={rollup['recall']:.3f} "
          f"partial={rollup['partial_recall']:.3f} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
