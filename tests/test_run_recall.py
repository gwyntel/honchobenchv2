"""Tests for bench.run_recall.resolve_source_text — pagination of
Honcho's messages/list (review item #9) and unresolved-count reporting.

The list route is paginated (50/page by default, max 100); a single
request only ever saw page 1, so long sessions silently lost later
sources. resolve_source_text now walks every page and returns counts
instead of an all-or-nothing bool.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import run_recall as rr  # noqa: E402


def _msg(mid, text):
    return {"id": mid, "content": text}


class TestResolveSourceText(unittest.TestCase):
    def setUp(self):
        self._orig_req = rr.req

    def tearDown(self):
        rr.req = self._orig_req

    def _concl(self, *cited_lists):
        return {"conclusions": [
            {"source_message_ids": cited} for cited in cited_lists]}

    def test_paginates_offset_pages(self):
        pages = {
            1: {"items": [_msg("m1", "one"), _msg("m2", "two")],
                "total": 3, "page": 1, "pages": 2, "size": 100},
            2: {"items": [_msg("m3", "three")],
                "total": 3, "page": 2, "pages": 2, "size": 100},
        }
        seen_pages = []

        def fake_req(base, method, path, body=None):
            page = int(path.split("page=")[1].split("&")[0])
            seen_pages.append(page)
            return pages[page]

        rr.req = fake_req
        concl = self._concl(["m1"], ["m3"])
        info = rr.resolve_source_text(
            "http://x", "ws", {"conversation_id": "c1"}, concl)
        self.assertEqual(seen_pages, [1, 2])
        self.assertTrue(info["resolved"])
        self.assertEqual(info["cited"], 2)
        self.assertEqual(info["resolved_count"], 2)
        self.assertEqual(info["unresolved_count"], 0)
        self.assertEqual(concl["conclusions"][0]["source_messages"],
                         [{"id": "m1", "text": "one"}])
        self.assertEqual(concl["conclusions"][1]["source_messages"],
                         [{"id": "m3", "text": "three"}])

    def test_reports_unresolved_count_not_all_or_nothing(self):
        def fake_req(base, method, path, body=None):
            return {"items": [_msg("m1", "one")], "total": 1,
                    "page": 1, "pages": 1, "size": 100}

        rr.req = fake_req
        concl = self._concl(["m1", "mX", "mY"])
        info = rr.resolve_source_text(
            "http://x", "ws", {"conversation_id": "c1"}, concl)
        self.assertTrue(info["resolved"])  # m1 resolved
        self.assertEqual(info["cited"], 3)
        self.assertEqual(info["resolved_count"], 1)
        self.assertEqual(info["unresolved_count"], 2)
        self.assertEqual(sorted(info["unresolved_ids"]), ["mX", "mY"])

    def test_plain_list_shape_still_works(self):
        rr.req = lambda b, m, p, body=None: [_msg("m1", "one")]
        concl = self._concl(["m1"])
        info = rr.resolve_source_text(
            "http://x", "ws", {"conversation_id": "c1"}, concl)
        self.assertTrue(info["resolved"])
        self.assertEqual(info["unresolved_count"], 0)

    def test_list_failure_reports_error_and_resolved_false(self):
        def boom(base, method, path, body=None):
            raise ConnectionError("down")

        rr.req = boom
        concl = self._concl(["m1"])
        info = rr.resolve_source_text(
            "http://x", "ws", {"conversation_id": "c1"}, concl)
        self.assertFalse(info["resolved"])
        self.assertIn("failed", info["error"])
        self.assertEqual(concl["conclusions"][0].get("source_messages"), None)

    def test_no_cited_sources_resolves_nothing(self):
        rr.req = lambda b, m, p, body=None: {"items": [_msg("m1", "one")],
                                             "total": 1, "page": 1,
                                             "pages": 1, "size": 100}
        info = rr.resolve_source_text(
            "http://x", "ws", {"conversation_id": "c1"}, self._concl([]))
        self.assertFalse(info["resolved"])
        self.assertEqual(info["cited"], 0)


if __name__ == "__main__":
    unittest.main()
