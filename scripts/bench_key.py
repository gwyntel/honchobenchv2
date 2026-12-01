#!/usr/bin/env python3
"""Issue / revoke a scoped per-run Plexus key for a bench run (clef-style auth).

The bench used to run everything — model-under-test AND judge — on one
static, unrestricted key (``.bench_plexus_key``). The clef pipeline runs
on dedicated scoped keys instead (``clef-flash``: 3 clef aliases only).
This module is the bench's copy of that shape:

    PLEXUS_ADMIN_KEY (env, never a file, never logged)
        -> PUT /v0/management/keys/honchobench-<ts> {secret, allowedModels,
                                                     expiresInMinutes, comment}
        -> the issued secret becomes PLEXUS_API_KEY for the run
        -> DELETE the key when the run ends

The management API shape was verified read-only against the gateway
(``PUT /v0/management/keys/<name>`` upserts; key objects carry
``allowedModels`` / ``allowedProviders`` / ``allowRawPassthrough`` /
``quotas`` / ``expiresAt`` / ``disabledAt``) — but the WRITE shape was
wrong until Dec 1, when the D–G run failed to start: the live route
rejects an absolute ``expiresAt`` (400 "Expiry timestamps are managed
by Plexus") and only takes relative ``expiresInMinutes``, and a bare
DELETE with ``Content-Type: application/json`` and no body 400s ("Body
cannot be empty..."). Both are fixed here and verified live
(issue -> GET -> DELETE -> 404 on a throwaway key). No live key is
issued by the tests — the HTTP layer is an injectable seam and
``--dry-run`` prints the request with the secret redacted.

The management API lives at the gateway ROOT (``https://host/v0/...``),
NOT under the ``/v1`` decisions base that ``launch.sh`` exports as
``HONCHOBENCH_BASE_URL`` — reading the management base from that var
sent revokes to ``…/v1/v0/management/keys/<name>`` (404, silently
swallowed), so per-run keys were never revoked (review item #1). The
management base now comes from its own var,
``HONCHOBENCH_MANAGEMENT_URL`` (default the gateway root); if only the
``/v1`` decisions base is set, a trailing ``/v1`` is stripped as a
fallback so a stale caller still hits the right URL.

``allowRawPassthrough`` is set explicitly false on every issued key:
verified live 2026-12-01 on the existing ``clef-flash`` key record,
which carries ``"allowRawPassthrough": false`` — so the
``allowedModels`` scoping cannot be bypassed via raw passthrough. The
explicit false is defence in depth in case the gateway default ever
changes.

Usage (from scripts/launch.sh):
    KEY=$(python3 scripts/bench_key.py issue --name honchobench-20261130-120000 \\
            --models honcho-bench-A,cloudflare/clef-flash,nomic-ai/nomic-embed-text-v1.5 \\
            --ttl-hours 24)
    python3 scripts/bench_key.py revoke --name honchobench-20261130-120000
    python3 scripts/bench_key.py issue --name x --models a --dry-run

The issued secret is printed to stdout and ONLY to stdout (logs go to
stderr) so the launcher can capture it into the process env without it
landing in a log file. Never write it to disk.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "https://plexus.nebulosa-bass.ts.net"
MANAGEMENT_PREFIX = "/v0/management/keys"

# The key name lands straight in a URL path — reject anything that
# could address a different key object (e.g. ``../../keys/<other>``).
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class BenchKeyError(RuntimeError):
    pass


def _validate_name(name: str) -> str:
    if not name or not _NAME_RE.match(name):
        raise BenchKeyError(
            f"invalid key name {name!r} — must match ^[A-Za-z0-9._-]+$ "
            "(the name lands in a management-API URL path)")
    return name


def _management_base_url(explicit: str | None) -> str:
    """Base URL for the management API (gateway root, no ``/v1`` suffix).

    Dedicated ``HONCHOBENCH_MANAGEMENT_URL`` wins; else strip a trailing
    ``/v1`` from ``HONCHOBENCH_BASE_URL`` (the decisions base
    ``launch.sh`` exports) so a caller who only set the decisions base
    still issues/revokes at the right URL; else the default host.
    """
    if explicit:
        return explicit.rstrip("/")
    env = os.environ.get("HONCHOBENCH_MANAGEMENT_URL", "").strip()
    if env:
        return env.rstrip("/")
    base = os.environ.get("HONCHOBENCH_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    if base.endswith("/v1"):
        base = base[:-len("/v1")].rstrip("/")
    return base or DEFAULT_BASE_URL


def _urlopen(req, timeout):        # monkeypatch seam for tests
    return urllib.request.urlopen(req, timeout=timeout)


def _admin_key() -> str:
    # 文言：管鑰只自環境來，不落文件，不入日誌。
    key = os.environ.get("PLEXUS_ADMIN_KEY", "")
    if not key:
        raise BenchKeyError(
            "PLEXUS_ADMIN_KEY is not set — per-run key issuance needs the "
            "Plexus admin key in the environment (never in a file or .env)")
    return key


def _request(method: str, path: str, admin_key: str, body: dict | None,
             base_url: str) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    # Content-Type only when there IS a body: a bare DELETE with
    # Content-Type: application/json and no body 400s ("Body cannot be
    # empty when content-type is set to 'application/json'"), which is
    # how every revoke silently failed before Dec 1.
    headers = {"x-admin-key": admin_key}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        base_url.rstrip("/") + path, data=data, method=method,
        headers=headers)
    try:
        resp = _urlopen(req, timeout=30)
        try:
            raw = resp.read().decode()
        finally:
            closer = getattr(resp, "close", None)
            if closer:
                closer()
        try:
            return json.loads(raw) if raw else {}
        except ValueError as e:
            raise BenchKeyError(
                f"management API {method} {path} -> HTTP 200 with "
                f"non-JSON body: {raw[:200]!r}") from e
    except urllib.error.HTTPError as e:
        raise BenchKeyError(
            f"management API {method} {path} -> HTTP {e.code}: "
            f"{e.read()[:400]!r}") from e


def issue_scoped_key(name: str, allowed_models: list[str], ttl_hours: float = 24,
                     base_url: str | None = None, admin_key: str | None = None,
                     secret: str | None = None, dry_run: bool = False) -> str:
    """Issue a scoped key. Returns the secret to use as PLEXUS_API_KEY.

    ``secret`` is injectable for tests; otherwise a fresh random secret is
    generated. If the server returns a secret in its response, that one
    wins (some gateways generate it). ``dry_run`` prints the request with
    the secret redacted and returns "" without calling the API.
    """
    admin_key = admin_key or _admin_key()
    _validate_name(name)
    if ttl_hours <= 0:
        raise BenchKeyError(
            f"ttl-hours must be > 0, got {ttl_hours} — refusing to issue "
            "an already-expired key")
    base_url = _management_base_url(base_url)
    models = sorted({m.strip() for m in allowed_models if m.strip()})
    if not models:
        raise BenchKeyError("no allowedModels — refusing to issue an unrestricted key")
    secret = secret or secrets.token_urlsafe(32)
    expires_minutes = int(ttl_hours * 60)
    if expires_minutes < 1:
        raise BenchKeyError(
            f"ttl-hours {ttl_hours} is under a minute — refusing to issue "
            "a key that is already expired")
    body = {"secret": secret, "allowedModels": models,
            # Relative expiry: the live route rejects an absolute
            # ``expiresAt`` (400 "Expiry timestamps are managed by
            # Plexus", Dec 1) — it only takes ``expiresInMinutes``.
            # Key objects read back carry a server-managed ``expiresAt``.
            "expiresInMinutes": expires_minutes,
            # 文言：直通之門，閉之；限域之鑰，不可繞之。
            # Verified live on the clef-flash key record (2026-12-01):
            # allowRawPassthrough=false. Set explicitly so the
            # allowedModels scoping holds even if the gateway default
            # ever changes.
            "allowRawPassthrough": False,
            "comment": f"honchobench per-run key {name} (auto-issued, revoke at run end)"}
    if dry_run:
        redacted = {**body, "secret": "<redacted>"}
        print(f"DRY RUN PUT {base_url}{MANAGEMENT_PREFIX}/{name} {json.dumps(redacted)}",
              file=sys.stderr)
        return ""
    resp = _request("PUT", f"{MANAGEMENT_PREFIX}/{name}", admin_key, body, base_url)
    # 文言：若服務自生其鑰，以服務之鑰為準；否則用所發之鑰。
    return resp.get("secret") or secret


def revoke_key(name: str, base_url: str | None = None,
               admin_key: str | None = None) -> None:
    """Delete a per-run key. Best-effort at run end; a missing key is fine."""
    admin_key = admin_key or _admin_key()
    _validate_name(name)
    base_url = _management_base_url(base_url)
    try:
        _request("DELETE", f"{MANAGEMENT_PREFIX}/{name}", admin_key, None, base_url)
    except BenchKeyError as e:
        print(f"warning: revoke {name} failed: {e}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("issue", help="issue a scoped per-run key; print only the secret")
    pi.add_argument("--name", required=True)
    pi.add_argument("--models", required=True,
                    help="comma-separated allowedModels (bench aliases + judge + embeddings)")
    pi.add_argument("--ttl-hours", type=float, default=24)
    pi.add_argument("--base-url", default=None)
    pi.add_argument("--dry-run", action="store_true")
    pr = sub.add_parser("revoke", help="delete a per-run key")
    pr.add_argument("--name", required=True)
    pr.add_argument("--base-url", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "issue":
        secret = issue_scoped_key(
            args.name, args.models.split(","), ttl_hours=args.ttl_hours,
            base_url=args.base_url, dry_run=args.dry_run)
        if secret:
            print(secret)  # stdout carries ONLY the secret (launcher captures it)
        return 0
    revoke_key(args.name, base_url=args.base_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
