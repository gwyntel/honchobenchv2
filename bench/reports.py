"""Aggregate per-alias benchmark results into JSON + markdown reports.

Reads the dict-of-dicts produced by bench.run, plus any runner JSON files on
disk, and emits:
  - reports/results.json   (machine-readable rollup)
  - reports/results.md     (human-readable summary)
  - reports/<alias>/SUMMARY.md
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _extract_metrics(alias_result: dict) -> dict[str, str]:
    """Pull the headline number out of each runner's result blob.

    Runner JSON schemas differ (longmem success_rate, beam per-ability,
    molecular averages, etc.). We keep it generic: surface exit_code + any
    obvious scalar metrics, and defer the precise parsing to the runner report.
    """
    metrics: dict[str, str] = {}
    for runner_name, r in alias_result.items():
        if runner_name in ("alias", "start"):
            continue
        if isinstance(r, dict):
            metrics[runner_name] = f"exit={r.get('exit_code', '?')}"
        else:
            metrics[runner_name] = str(r)
    return metrics


def count_skipped_verdicts(obj) -> int:
    """Count skip-marked judge verdicts anywhere in a runner JSON blob.

    Clef-style: over-budget rows are terminal-skipped, never silently
    scored 0. The patched vendored judges return ``{"skipped": True, ...}``
    verdicts (beam) or carry the flag in the judgment dict (longmem /
    locomo); the recall scorer reports ``n_skipped`` separately. This
    walker counts them wherever they land in the runner JSONs so the
    report shows the skip outcome next to the headline numbers.
    """
    if isinstance(obj, dict):
        return (1 if obj.get("skipped") is True else 0) + sum(
            count_skipped_verdicts(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_skipped_verdicts(v) for v in obj)
    return 0


def runner_skip_counts(alias_dir: Path) -> dict[str, int]:
    """Per-runner skip counts from the runner JSON files on disk."""
    out: dict[str, int] = {}
    for name in ("longmem", "locomo", "beam", "oolong", "recall"):
        path = alias_dir / f"{name}.json"
        if not path.exists():
            continue
        try:
            blob = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        # recall.json carries n_skipped natively; the rest carry skip flags.
        if name == "recall":
            n = blob.get("n_skipped", 0) if isinstance(blob, dict) else 0
        else:
            n = count_skipped_verdicts(blob)
        if n:
            out[name] = n
    return out


def write_results(results: dict[str, dict], out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "results.json").write_text(json.dumps(results, indent=2))

    lines = [
        "# HonchoBench results",
        "",
        f"generated: {datetime.now(timezone.utc).isoformat()}",
        f"aliases: {', '.join(results.keys())}",
        "",
    ]
    for alias, r in results.items():
        lines.append(f"## {alias}")
        for runner_name, rr in r.items():
            if runner_name in ("alias", "start"):
                continue
            if isinstance(rr, dict):
                lines.append(f"- **{runner_name}**: exit={rr.get('exit_code', '?')}")
            else:
                lines.append(f"- **{runner_name}**: {rr}")
        skips = runner_skip_counts(out_root / alias)
        if skips:
            lines.append("- **judge skips (over budget, terminal — not scored 0):** "
                         + ", ".join(f"{k}={v}" for k, v in skips.items()))
        lines.append("")

    (out_root / "results.md").write_text("\n".join(lines))

    # per-alias summary (rebuilt whole each call — never append, or a second
    # write_results call would duplicate the recall section below).
    for alias, r in results.items():
        alias_dir = out_root / alias
        alias_dir.mkdir(parents=True, exist_ok=True)
        text = (f"# {alias}\n\n"
                + "\n".join(f"- {k}: {v}" for k, v in _extract_metrics(r).items()))
        skips = runner_skip_counts(alias_dir)
        if skips:
            text += ("\n\n- judge skips (over budget, terminal): "
                     + ", ".join(f"{k}={v}" for k, v in skips.items()))
        recall = alias_dir / "recall.json"
        if recall.exists():
            from bench.scoring.recall import render_md  # cheap local import
            text += "\n\n" + render_md(json.loads(recall.read_text()))
        (alias_dir / "SUMMARY.md").write_text(text)
