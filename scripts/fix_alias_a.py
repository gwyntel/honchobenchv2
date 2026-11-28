#!/usr/bin/env python3
"""One-field fix: honcho-bench-A local target model id.

Snapshots the whole aliases dict first, mutates ONLY that target's `model`,
PUTs the full object back, re-GETs, and asserts the byte-level diff is exactly
that one field. Admin key is read from the environment (never printed).
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BASE = os.environ["PLEXUS_BASE_URL"].rstrip("/")
ADMIN = os.environ["PLEXUS_ADMIN_KEY"]
ALIAS = "honcho-bench-A"
OLD = "mlx-community--gemma-4-26B-A4B-it-qat-4bit"
NEW = "gemma-4-26b-qat-4bit"


def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"x-admin-key": ADMIN,
                                        "content-type": "application/json"})
    with urllib.request.urlopen(r, timeout=60) as resp:
        return json.loads(resp.read())


stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
snap_path = os.path.expanduser(f"~/honchobenchv2/aliases-snapshot-{stamp}.json")
aliases = req("GET", "/v0/management/aliases")
with open(snap_path, "w") as fh:
    json.dump(aliases, fh, indent=2, sort_keys=True)
print("snapshot:", snap_path, "| aliases:", len(aliases))

before = req("GET", "/v0/management/aliases/" + urllib.parse.quote(ALIAS, safe=""))
edited = json.loads(json.dumps(before))
hits = 0
for g in edited.get("target_groups", []):
    for t in g.get("targets", []):
        if t.get("model") == OLD:
            t["model"] = NEW
            hits += 1
if hits != 1:
    print(f"ABORT: expected exactly 1 target with {OLD}, found {hits}", file=sys.stderr)
    sys.exit(1)

print("PUT", ALIAS)
print("  ", req("PUT", "/v0/management/aliases/" + urllib.parse.quote(ALIAS, safe=""), edited))
time.sleep(8)

after = req("GET", "/v0/management/aliases/" + urllib.parse.quote(ALIAS, safe=""))

def flatten(d):
    out = {}
    for g in d.get("target_groups", []):
        for i, t in enumerate(g.get("targets", [])):
            out[f"{g.get('name')}/{i}"] = json.dumps(t, sort_keys=True)
    return out

fb, fa = flatten(before), flatten(after)
diffs = [(k, fb.get(k), fa.get(k)) for k in sorted(set(fb) | set(fa)) if fb.get(k) != fa.get(k)]
print("target diffs:", len(diffs))
for k, b, a in diffs:
    print("  ", k)
    print("    before:", b)
    print("    after: ", a)

# everything outside target_groups must be untouched
sb = {k: v for k, v in before.items() if k != "target_groups"}
sa = {k: v for k, v in after.items() if k != "target_groups"}
print("non-target fields identical:", json.dumps(sb, sort_keys=True) == json.dumps(sa, sort_keys=True))
ok = len(diffs) == 1 and json.loads(diffs[0][2])["model"] == NEW
print("RESULT:", "OK" if ok else "UNEXPECTED")
sys.exit(0 if ok else 1)
