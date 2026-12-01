#!/usr/bin/env python3
"""Enable exactly one target: cloudflare/clef-flash -> neuralwatt/clef-flash.

Read-modify-write with snapshot, then assert the diff is exactly one
`enabled` flag flipping false -> true. Admin key from env, never printed.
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
ALIAS = "cloudflare/clef-flash"
PROVIDER = "neuralwatt"
MODEL = "clef-flash"


def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"x-admin-key": ADMIN,
                                        "content-type": "application/json"})
    with urllib.request.urlopen(r, timeout=60) as resp:
        return json.loads(resp.read())


stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
snap = os.path.expanduser(f"~/honchobenchv2/aliases-snapshot-{stamp}.json")
aliases = req("GET", "/v0/management/aliases")
with open(snap, "w") as fh:
    json.dump(aliases, fh, indent=2, sort_keys=True)
print("snapshot:", snap, "| aliases:", len(aliases))

path = "/v0/management/aliases/" + urllib.parse.quote(ALIAS, safe="")
before = req("GET", path)
edited = json.loads(json.dumps(before))
hits = 0
for g in edited.get("target_groups", []):
    for t in g.get("targets", []):
        if t.get("provider") == PROVIDER and t.get("model") == MODEL and t.get("enabled") is False:
            t["enabled"] = True
            hits += 1
if hits != 1:
    print(f"ABORT: expected exactly 1 disabled {PROVIDER}/{MODEL} target, found {hits}", file=sys.stderr)
    sys.exit(1)

print("PUT", ALIAS, "->", req("PUT", path, edited))
time.sleep(8)
after = req("GET", path)


def flat(d):
    out = {}
    for g in d.get("target_groups", []):
        for i, t in enumerate(g.get("targets", [])):
            out[f"{g.get('name')}/{i}"] = json.dumps(t, sort_keys=True)
    return out


fb, fa = flat(before), flat(after)
diffs = [(k, fb.get(k), fa.get(k)) for k in sorted(set(fb) | set(fa)) if fb.get(k) != fa.get(k)]
print("target diffs:", len(diffs))
for k, b, a in diffs:
    print(" ", k)
    print("   before:", b)
    print("   after: ", a)
sb = {k: v for k, v in before.items() if k != "target_groups"}
sa = {k: v for k, v in after.items() if k != "target_groups"}
same = json.dumps(sb, sort_keys=True) == json.dumps(sa, sort_keys=True)
print("non-target fields identical:", same)
ok = len(diffs) == 1 and json.loads(diffs[0][2]).get("enabled") is True and same
print("RESULT:", "OK" if ok else "UNEXPECTED")
sys.exit(0 if ok else 1)
