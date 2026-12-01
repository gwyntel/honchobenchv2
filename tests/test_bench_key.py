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
        self._orig_urlopen = bk._urlopen

    def tearDown(self):
        os.environ.pop("PLEXUS_ADMIN_KEY", None)
        bk._urlopen = self._orig_urlopen  # restore the monkeypatched seam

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
        # Relative expiry: the live route rejects absolute expiresAt
        # (400 "Expiry timestamps are managed by Plexus", Dec 1).
        self.assertEqual(calls["body"]["expiresInMinutes"], 24 * 60)
        self.assertNotIn("expiresAt", calls["body"])

    def test_sub_hour_ttl_rounds_to_minutes(self):
        calls = {}

        def fake_urlopen(req, timeout):
            calls["body"] = json.loads(req.data)
            return FakeResponse({})

        bk._urlopen = fake_urlopen
        bk.issue_scoped_key("k", ["m"], ttl_hours=0.5,
                            base_url="https://g", secret="s")
        self.assertEqual(calls["body"]["expiresInMinutes"], 30)

    def test_sub_minute_ttl_rejected(self):
        with self.assertRaises(bk.BenchKeyError):
            bk.issue_scoped_key("k", ["m"], ttl_hours=0.001,
                                base_url="https://g")

    def test_issue_sets_content_type_json(self):
        calls = {}

        def fake_urlopen(req, timeout):
            calls["content_type"] = req.headers.get("Content-type")
            return FakeResponse({})

        bk._urlopen = fake_urlopen
        bk.issue_scoped_key("k", ["m"], base_url="https://g", secret="s")
        self.assertEqual(calls["content_type"], "application/json")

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
            calls["content_type"] = req.headers.get("Content-type")
            calls["data"] = req.data
            return FakeResponse({})

        bk._urlopen = fake_urlopen
        bk.revoke_key("k", base_url="https://g")
        self.assertEqual(calls["method"], "DELETE")
        self.assertEqual(calls["url"], "https://g/v0/management/keys/k")
        # A bare DELETE with Content-Type: application/json and no body
        # 400s ("Body cannot be empty...") — revoke must send no
        # Content-Type at all (Dec 1).
        self.assertIsNone(calls["content_type"])
        self.assertIsNone(calls["data"])

    def test_missing_admin_key_raises_without_a_call(self):
        del os.environ["PLEXUS_ADMIN_KEY"]

        def boom(req, timeout):
            raise AssertionError("no key, no call")

        bk._urlopen = boom
        with self.assertRaises(bk.BenchKeyError):
            bk.issue_scoped_key("k", ["m"], base_url="https://g")


class TestValidation(unittest.TestCase):
    def setUp(self):
        os.environ["PLEXUS_ADMIN_KEY"] = "admin-test"
        self._orig_urlopen = bk._urlopen
        bk._urlopen = lambda req, timeout: FakeResponse({})

    def tearDown(self):
        os.environ.pop("PLEXUS_ADMIN_KEY", None)
        bk._urlopen = self._orig_urlopen

    def test_path_traversal_name_rejected(self):
        with self.assertRaises(bk.BenchKeyError):
            bk.issue_scoped_key("../../keys/other", ["m"], base_url="https://g")
        with self.assertRaises(bk.BenchKeyError):
            bk.revoke_key("../../keys/other", base_url="https://g")

    def test_name_with_space_or_slash_rejected(self):
        for bad in ("has space", "has/slash", "", "a?b=c"):
            with self.assertRaises(bk.BenchKeyError, msg=bad):
                bk.issue_scoped_key(bad, ["m"], base_url="https://g")

    def test_dotted_dashed_names_ok(self):
        bk.issue_scoped_key("honchobench-20261130-120000-123-456",
                            ["m"], base_url="https://g")

    def test_nonpositive_ttl_rejected(self):
        with self.assertRaises(bk.BenchKeyError):
            bk.issue_scoped_key("k", ["m"], ttl_hours=0, base_url="https://g")
        with self.assertRaises(bk.BenchKeyError):
            bk.issue_scoped_key("k", ["m"], ttl_hours=-5, base_url="https://g")


class TestManagementBaseUrl(unittest.TestCase):
    """Review item #1: the management base is the gateway root, never /v1."""

    def setUp(self):
        os.environ["PLEXUS_ADMIN_KEY"] = "admin-test"
        self._orig_urlopen = bk._urlopen

    def tearDown(self):
        os.environ.pop("PLEXUS_ADMIN_KEY", None)
        bk._urlopen = self._orig_urlopen
        os.environ.pop("HONCHOBENCH_BASE_URL", None)
        os.environ.pop("HONCHOBENCH_MANAGEMENT_URL", None)

    def _capture(self):
        calls = {}

        def fake_urlopen(req, timeout):
            calls["url"] = req.full_url
            calls["method"] = req.get_method()
            return FakeResponse({})

        bk._urlopen = fake_urlopen
        return calls

    def test_v1_decisions_base_is_stripped_for_revoke(self):
        # launch.sh exports HONCHOBENCH_BASE_URL=.../v1; revoke must still
        # DELETE .../v0/management/keys/<name>, not .../v1/v0/...
        os.environ["HONCHOBENCH_BASE_URL"] = "https://plexus.nebulosa-bass.ts.net/v1"
        calls = self._capture()
        bk.revoke_key("k")
        self.assertEqual(calls["url"],
                         "https://plexus.nebulosa-bass.ts.net/v0/management/keys/k")

    def test_v1_decisions_base_is_stripped_for_issue(self):
        os.environ["HONCHOBENCH_BASE_URL"] = "https://plexus.nebulosa-bass.ts.net/v1"
        calls = self._capture()
        bk.issue_scoped_key("k", ["m"], secret="s")
        self.assertEqual(calls["url"],
                         "https://plexus.nebulosa-bass.ts.net/v0/management/keys/k")

    def test_dedicated_management_url_wins(self):
        os.environ["HONCHOBENCH_BASE_URL"] = "https://plexus.nebulosa-bass.ts.net/v1"
        os.environ["HONCHOBENCH_MANAGEMENT_URL"] = "https://mgmt.example.test"
        calls = self._capture()
        bk.revoke_key("k")
        self.assertEqual(calls["url"],
                         "https://mgmt.example.test/v0/management/keys/k")

    def test_issue_sets_allow_raw_passthrough_false(self):
        calls = {}

        def fake_urlopen(req, timeout):
            calls["body"] = json.loads(req.data)
            return FakeResponse({})

        bk._urlopen = fake_urlopen
        bk.issue_scoped_key("k", ["m"], base_url="https://g", secret="s")
        self.assertIs(calls["body"]["allowRawPassthrough"], False)


class TestRequestErrors(unittest.TestCase):
    def setUp(self):
        self._orig_urlopen = bk._urlopen

    def tearDown(self):
        bk._urlopen = self._orig_urlopen

    def test_non_json_200_raises_bench_key_error(self):
        class RawResponse:
            def read(self):
                return b"<html>not json</html>"

        bk._urlopen = lambda req, timeout: RawResponse()
        with self.assertRaises(bk.BenchKeyError):
            bk._request("GET", "/v0/management/keys/k", "admin", None, "https://g")


if __name__ == "__main__":
    unittest.main()
