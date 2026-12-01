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


def _page_items(raw):
    """Normalize one messages/list page -> (items, total, pages, next_cursor).

    Honcho's ``POST .../messages/list`` is paginated (``Page`` /
    ``CursorPage``; offset mode defaults to 50/page, max 100). Shapes:
    ``{"items": [...], "total": N, "pages": P}`` (offset page),
    ``{"items": [...], "next": <cursor>}`` (cursor page), a plain list
    (single page), or ``{"messages": [...]}`` (legacy). ``total``/``pages``
    are None when the shape does not carry them.
    """
    if isinstance(raw, list):
        return raw, len(raw), 1, None
    if not isinstance(raw, dict):
        return [], 0, 1, None
    items = raw.get("items") or raw.get("messages") or []
    if not isinstance(items, list):
        items = []
    total = raw.get("total")
    pages = raw.get("pages")
    nxt = raw.get("next")
    if total is None and pages is None and nxt is None:
        # No pagination fields — treat as the whole (single) page.
        return items, len(items), 1, None
    return items, total, pages, nxt


def resolve_source_text(base, ws, convo, concl):
    """Attach cited source message TEXT to each conclusion (clef-style grounding).

    The ``overclaims`` question asks about the fact AND the conclusion's
    cited source messages, so the judge must see the message text, not
    bare ids. Honcho's message list lives at POST
    ``/workspaces/{ws}/sessions/{cid}/messages/list`` (SDK route
    ``messages_list``) and is PAGINATED (50/page by default, max 100) —
    a single request only ever sees the first page, so long sessions
    silently lose later sources. This walks every page (offset mode,
    ``size=100``; cursor mode if the server answers with one).

    Returns a dict — never just a bool — so the report can say HOW MUCH
    grounding is missing instead of all-or-nothing::

        {"resolved": bool,        # any cited source resolved at all
         "cited": int,            # cited source_message_ids in total
         "resolved_count": int,   # of them found in the message list
         "unresolved_count": int,
         "unresolved_ids": [str],
         "error": str | None}     # set when the list request itself failed

    Resolution is best-effort: any failure leaves the conclusions
    untouched and reports ``resolved: False`` (with the error), so the
    report can flag the grounding gap instead of judging ungrounded.
    Attaches to the ORIGINAL conclusion dicts — ``score_conversation``
    normalizes from these, and ``normalize_conclusions`` now preserves
    ``source_messages``.
    """
    by_id = {}
    error = None
    page = 1
    cursor = None
    for _ in range(10000):  # safety bound on page walks
        try:
            if cursor:
                path = (f"/workspaces/{ws}/sessions/{convo['conversation_id']}"
                        f"/messages/list?cursor={cursor}&size=100")
            else:
                path = (f"/workspaces/{ws}/sessions/{convo['conversation_id']}"
                        f"/messages/list?page={page}&size=100")
            raw = req(base, "POST", path, {"filters": {}})
        except Exception as e:
            error = f"messages/list request failed: {e}"
            break
        items, total, pages, nxt = _page_items(raw)
        for m in items:
            if not isinstance(m, dict):
                continue
            mid = m.get("id")
            text = m.get("content", m.get("text", ""))
            if mid and isinstance(text, str):
                by_id[mid] = text
        if nxt:
            cursor = nxt
            continue
        if total is not None:
            if len(by_id) >= total or page >= (pages or 1):
                break
        elif len(items) < 100:
            break
        page += 1
    else:
        error = "messages/list pagination exceeded 10000 pages"
    if error and not by_id:
        # Total failure: leave the conclusions untouched (nothing to
        # attach) and report resolved=False with the error.
        return {"resolved": False, "cited": 0, "resolved_count": 0,
                "unresolved_count": 0, "unresolved_ids": [], "error": error}
    items = (concl.get("conclusions") or concl.get("items") or []
             if isinstance(concl, dict) else concl)
    if not isinstance(items, list):
        return {"resolved": False, "cited": 0, "resolved_count": 0,
                "unresolved_count": 0, "unresolved_ids": [], "error": error}
    cited = 0
    resolved_count = 0
    unresolved_ids = []
    for orig in items:
        if not isinstance(orig, dict):
            continue
        texts = [{"id": mid, "text": by_id[mid]}
                 for mid in (orig.get("source_message_ids") or [])
                 if mid in by_id]
        orig["source_messages"] = texts
        for mid in (orig.get("source_message_ids") or []):
            cited += 1
            if mid in by_id:
                resolved_count += 1
            elif mid not in unresolved_ids:
                unresolved_ids.append(mid)
    return {"resolved": resolved_count > 0, "cited": cited,
            "resolved_count": resolved_count,
            "unresolved_count": len(unresolved_ids),
            "unresolved_ids": unresolved_ids, "error": error}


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
        # 文言：引文須見原文，勿使判官憑號斷言；解不出則記之——解出幾何，
        # 未解幾何，皆報之，勿以全有或全無蔽之。
        info = resolve_source_text(base, f"recall_{cid}", c, concl)
        if not info["resolved"]:
            print("    warning: could not resolve cited source message text "
                  "(overclaims falls back to conclusion-vs-fact)", flush=True)
        elif info["unresolved_count"]:
            print(f"    warning: {info['unresolved_count']} of {info['cited']} "
                  f"cited source messages unresolved "
                  f"({', '.join(info['unresolved_ids'][:5])}"
                  f"{'...' if len(info['unresolved_ids']) > 5 else ''}) — "
                  "overclaims judges conclusion-vs-fact for those", flush=True)
        scored = R.score_conversation(
            cid, labels[cid]["explicit_facts"], concl, judge_fn_recall)
        scored["source_text_missing"] = not info["resolved"]
        scored["source_text_unresolved"] = info["unresolved_count"]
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
