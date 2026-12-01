"""Tests for scripts/patch_honcho.py — the highest-blast-radius file in
the repo (exact-string rewriting of vendored honcho).

Review item #10: the suite previously had no coverage here, so the next
vendored-honcho bump could silently change patch behaviour. Two layers:

- a synthetic fixture tree built from the PATCHES table itself (always
  runs): proves apply() + --strict mechanics, including the follow-up
  blocks whose old-strings are earlier blocks' replacement text;
- the pinned tree (skipped unless _vendor/honcho or
  HONCHOBENCH_HONCHO_TREE exists): proves every old-string still matches
  upstream plastic-labs/honcho@2addbf62 and the patched files compile.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import patch_honcho as ph  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_SCRIPT = REPO_ROOT / "scripts" / "patch_honcho.py"


def _fixture_from_patches(tmp: Path) -> Path:
    """Build a bench dir whose files contain every patch old-string.

    A follow-up block's old-string IS an earlier block's replacement
    text (it applies to a tree the earlier block just rewrote), so it
    is NOT written into the fixture separately — apply() writes it, the
    follow-up finds it, exactly like on a real tree. Writing both
    copies would make apply() non-idempotent on the fixture (a second
    run would re-apply the follow-up to the leftover copy).
    """
    bench = tmp / "tests" / "bench"
    bench.mkdir(parents=True)
    by_file: dict[str, list[str]] = {}
    seen_new: list[str] = []
    for rel, old, new in ph.PATCHES:
        if any(old in n for n in seen_new):
            continue  # follow-up old: an earlier block's replacement text
        by_file.setdefault(rel, []).append(old)
        seen_new.append(new)
    for rel, olds in by_file.items():
        (bench / rel).write_text("\n".join(olds))
    return bench


class TestApplyFixture(unittest.TestCase):
    def test_apply_then_strict_passes(self):
        with tempfile.TemporaryDirectory() as td:
            bench = _fixture_from_patches(Path(td))
            applied = ph.apply(bench)
            self.assertTrue(applied, "no patches applied to the fixture")
            rc = subprocess.run(
                [sys.executable, str(PATCH_SCRIPT), str(bench.parent.parent),
                 "--strict"], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)

    def test_apply_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            bench = _fixture_from_patches(Path(td))
            first = ph.apply(bench)
            second = ph.apply(bench)
            self.assertTrue(first)
            self.assertEqual(second, [])

    def test_fully_skipped_beam_blocks_present_after_patch(self):
        # Review item #3: a fully-skipped beam conversation must score
        # None, never 0.0, and the headline average must exclude it.
        with tempfile.TemporaryDirectory() as td:
            bench = _fixture_from_patches(Path(td))
            ph.apply(bench)
            beam = (bench / "beam.py").read_text()
            common = (bench / "beam_common.py").read_text()
            self.assertIn('result["overall_score"] = None', beam)
            self.assertIn('if result["overall_score"] is None:', beam)
            self.assertIn("overall_score: float | None", common)
            self.assertIn('if r.get("overall_score") is not None', common)
            # both summary sites (print + JSON) exclude None
            self.assertEqual(
                common.count('if r.get("overall_score") is not None'), 2)


def _pinned_bench_dir():
    env = os.environ.get("HONCHOBENCH_HONCHO_TREE", "")
    if env:
        return Path(env) / "tests" / "bench"
    return REPO_ROOT / "_vendor" / "honcho" / "tests" / "bench"


class TestPinnedTree(unittest.TestCase):
    @unittest.skipUnless(_pinned_bench_dir().exists(),
                         "pinned honcho tree not present "
                         "(_vendor/honcho or HONCHOBENCH_HONCHO_TREE)")
    def test_every_old_string_matches_pinned_tree(self):
        # Chained patches: a patch's old-string may not exist in the
        # pristine tree because an EARLIER patch in the same run writes
        # it — the judge-block olds contain the os.getenv model line an
        # earlier block writes, and every follow-up old IS an earlier
        # block's replacement text. Those are derivable, not drift.
        bench = _pinned_bench_dir()
        missing = []
        for idx, (rel, old, _new) in enumerate(ph.PATCHES):
            text = (bench / rel).read_text()
            if old in text or _new in text:
                continue
            derivable = any(
                old == new_j or new_j in old or old in new_j
                for j, (_r, _o, new_j) in enumerate(ph.PATCHES) if j < idx)
            if not derivable:
                missing.append((idx, rel))
        self.assertEqual(missing, [],
                         "patch old-strings that match neither the pinned "
                         "tree, an already-patched tree, nor an earlier "
                         "patch's replacement text (upstream drift?)")

    @unittest.skipUnless(_pinned_bench_dir().exists(),
                         "pinned honcho tree not present "
                         "(_vendor/honcho or HONCHOBENCH_HONCHO_TREE)")
    def test_patch_strict_on_fresh_copy_of_pinned_tree(self):
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "honcho"
            shutil.copytree(_pinned_bench_dir().parent.parent, copy)
            rc = subprocess.run(
                [sys.executable, str(PATCH_SCRIPT), str(copy), "--strict"],
                capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            # patched files still compile
            for rel in dict.fromkeys(r for r, _o, _n in ph.PATCHES):
                out = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(copy / "tests" / "bench" / rel)],
                    capture_output=True, text=True)
                self.assertEqual(out.returncode, 0, out.stderr)


if __name__ == "__main__":
    unittest.main()
