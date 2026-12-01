"""Unit tests for scripts.bench_key — scoped per-run key issuance, stubbed HTTP."""
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import bench_key as bk  # noqa: E402


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()


class TestIssue(unittest.TestCase):
    def setUp(self):
        os.environ["PLEXUS_ADMIN_KEY"] = "admin-test"

    def tearDown(self):
        os.environ.pop("PLEXUS_ADMIN_KEY", None)

    def test_issue_puts_scoped_key_and_returns_secret(self):
        calls = {}

        def fake_urlopen(req, timeout):
            calls["method"] = req.get_method()
            calls["url"] = req.full_url
            calls["admin"] = req.headers.get("X-admin-key")
            calls["body"] = json.loads(req.data)
            return FakeResponse({})

        bk._urlopen = fake_urlopen
        secret = bk.issue_scoped_key(
            "honchobench-test", ["b-alias", "cloudflare/clef-flash", "b-alias"],
            ttl_hours=24, base_url="https://g", secret="sk-issued")
        self.assertEqual(secret, "sk-issued")
        self.assertEqual(calls["method"], "PUT")
        self.assertEqual(calls["url"], "https://g/v0/management/keys/honchobench-test")
        self.assertEqual(calls["admin"], "admin-test")
        self.assertEqual(calls["body"]["secret"], "sk-issued")
        # deduped + sorted, no unrestricted key
        self.assertEqual(calls["body"]["allowedModels"],
                         ["b-alias", "cloudflare/clef-flash"])
        self.assertIn("expiresAt", calls["body"])

    def test_server_returned_secret_wins(self):
        bk._urlopen = lambda req, timeout: FakeResponse({"secret": "sk-server"})
        secret = bk.issue_scoped_key(
            "k", ["m"], base_url="https://g", secret="sk-local")
        self.assertEqual(secret, "sk-server")

    def test_empty_models_refuses_unrestricted_key(self):
        with self.assertRaises(bk.BenchKeyError):
            bk.issue_scoped_key("k", ["  ", ""], base_url="https://g")

    def test_dry_run_calls_nothing_and_redacts_secret(self):
        def boom(req, timeout):
            raise AssertionError("dry run must not POST")
        bk._urlopen = boom
        secret = bk.issue_scoped_key("k", ["m"], base_url="https://g", dry_run=True)
        self.assertEqual(secret, "")

    def test_revoke_deletes(self):
        calls = {}

        def fake_urlopen(req, timeout):
            calls["method"] = req.get_method()
            calls["url"] = req.full_url
            return FakeResponse({})

        bk._urlopen = fake_urlopen
        bk.revoke_key("k", base_url="https://g")
        self.assertEqual(calls["method"], "DELETE")
        self.assertEqual(calls["url"], "https://g/v0/management/keys/k")

    def test_missing_admin_key_raises_without_a_call(self):
        del os.environ["PLEXUS_ADMIN_KEY"]

        def boom(req, timeout):
            raise AssertionError("no key, no call")

        bk._urlopen = boom
        with self.assertRaises(bk.BenchKeyError):
            bk.issue_scoped_key("k", ["m"], base_url="https://g")


if __name__ == "__main__":
    unittest.main()
