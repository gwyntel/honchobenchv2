"""Unit tests for bench.run harness lifecycle + bench.reports + run_recall 409s.

Covers PR #1 review findings 1 (manual mode), 3 (RUNNERS filter strip),
7 (recall re-run 409s) and the reports.py SUMMARY.md duplication nit.
Stdlib unittest only; no live honcho, docker, or Plexus calls — everything
behind the waits/subprocess/HTTP is mocked.
"""
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bench.run as run_mod
import bench.reports as reports_mod
import bench.run_recall as recall_mod


class TestParseRunners(unittest.TestCase):
    def test_strips_whitespace(self):
        self.assertEqual(run_mod._parse_runners("longmem, locomo"),
                         {"longmem", "locomo"})
        self.assertEqual(run_mod._parse_runners("beam,, oolong ,"),
                         {"beam", "oolong"})

    def test_empty(self):
        self.assertEqual(run_mod._parse_runners(""), set())
        self.assertEqual(run_mod._parse_runners("   "), set())


class TestHarnessModes(unittest.TestCase):
    def _harness(self):
        return run_mod.Harness(env={}, port=8123, alias="t")

    def test_start_manual_waits_only_for_api_port(self):
        h = self._harness()
        with mock.patch.dict(os.environ, {"HONCHOBENCH_START": "manual"}), \
             mock.patch.object(run_mod, "_wait_ports_free") as wait_ports, \
             mock.patch.object(run_mod, "_wait_no_harness_containers") as wait_cont, \
             mock.patch.object(run_mod, "_harness_containers") as containers, \
             mock.patch("subprocess.run") as run, \
             mock.patch.object(run_mod.Harness, "_wait_ready"):
            containers.return_value = ["stale"]
            h.start()
            wait_cont.assert_not_called()
            wait_ports.assert_called_once_with([8123], timeout=60)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][:2], ["bash", mock.ANY])

    def test_start_harness_waits_for_db_ports_and_containers(self):
        h = self._harness()
        with mock.patch.dict(os.environ, {"HONCHOBENCH_START": "harness"}), \
             mock.patch.object(run_mod, "_wait_ports_free") as wait_ports, \
             mock.patch.object(run_mod, "_wait_no_harness_containers") as wait_cont, \
             mock.patch.object(run_mod, "_harness_containers", return_value=["abc"]), \
             mock.patch("subprocess.Popen") as popen, \
             mock.patch.object(run_mod.Harness, "_wait_ready"), \
             mock.patch("builtins.open", mock.mock_open()):
            h.start()
            wait_cont.assert_called_once_with(timeout=60)
            wait_ports.assert_called_once_with([5433, 6379, 8123], timeout=60)
            popen.assert_called_once()

    def test_stop_manual_waits_only_for_api_port(self):
        h = self._harness()
        with mock.patch.dict(os.environ, {"HONCHOBENCH_START": "manual"}), \
             mock.patch.object(run_mod, "_wait_ports_free") as wait_ports, \
             mock.patch.object(run_mod, "_wait_no_harness_containers") as wait_cont, \
             mock.patch("subprocess.run"):
            h.stop()
            wait_cont.assert_not_called()
            wait_ports.assert_called_once_with([8123], timeout=120)

    def test_stop_harness_waits_for_containers_and_ports(self):
        h = self._harness()
        with mock.patch.dict(os.environ, {"HONCHOBENCH_START": "harness"}), \
             mock.patch.object(run_mod, "_wait_ports_free") as wait_ports, \
             mock.patch.object(run_mod, "_wait_no_harness_containers") as wait_cont, \
             mock.patch("subprocess.run"):
            h.stop()
            wait_cont.assert_called_once_with(timeout=120)
            wait_ports.assert_called_once_with([5433, 6379, 8123], timeout=120)

    def test_stop_timeout_warns_instead_of_killing_the_run(self):
        h = self._harness()
        with mock.patch.dict(os.environ, {"HONCHOBENCH_START": "harness"}), \
             mock.patch.object(run_mod, "_wait_ports_free",
                               side_effect=TimeoutError("still busy")), \
             mock.patch.object(run_mod, "_wait_no_harness_containers"), \
             mock.patch("subprocess.run"):
            h.stop()  # must not raise — benchmark_alias records the alias


class TestReportsIdempotent(unittest.TestCase):
    def test_double_write_results_does_not_duplicate_recall(self):
        rollup = {
            "recall": 0.5, "covered": 1, "n_facts": 2, "partial_recall": 0.5,
            "partial": 1, "missing": 0, "weighted_recall": 0.5, "linked_share": 1.0,
            "per_conversation": [{"conversation_id": "c1", "n_facts": 2, "covered": 1,
                                  "partial": 1, "missing": 0, "recall": 0.5}],
            "missing_facts": [], "overclaimed_conclusions": [],
        }
        results = {"alias-a": {"alias": "alias-a", "start": "ok",
                               "longmem": {"exit_code": 0}}}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "alias-a").mkdir()
            (out / "alias-a" / "recall.json").write_text(json.dumps(rollup))
            reports_mod.write_results(results, out)
            reports_mod.write_results(results, out)
            text = (out / "alias-a" / "SUMMARY.md").read_text()
            self.assertEqual(text.count("## Recall (explicit facts)"), 1)


class TestCreateOrExists(unittest.TestCase):
    def test_409_returns_none(self):
        def boom(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 409, "Conflict", {}, None)
        with mock.patch.object(recall_mod.urllib.request, "urlopen", boom):
            self.assertIsNone(
                recall_mod._create_or_exists("http://x/v3", "POST", "/workspaces", {"id": "w"}))

    def test_other_errors_reraise(self):
        def boom(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 500, "Server Error", {}, None)
        with mock.patch.object(recall_mod.urllib.request, "urlopen", boom):
            with self.assertRaises(urllib.error.HTTPError):
                recall_mod._create_or_exists("http://x/v3", "POST", "/workspaces", {"id": "w"})


if __name__ == "__main__":
    unittest.main()
