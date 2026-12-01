# Clef-style judging

This branch migrates bench judging from the decision-model approach as
shipped in PR #1 toward the pattern the clef judge pipeline uses for
Plexus trace judging (`run_judge_ct.py` on Claire's box, judged report
`plexus-judged-report-2026-11-29.md`). The unit of judging stays the
**bench row** (a QA triple, a beam question, one fact/conclusion pair) —
clef judges whole traces, bench judges rows — but the row is now
judged the way clef judges a trace: whole state in, budget-checked,
terminal skip when over budget, scoped key for the run.

## 1. Judge state = whole context

Each judge now receives the full state it needs, named in its
instructions (decision-models rule: name the state path).

| Judge | Change |
|---|---|
| beam `judge_nuggets` | `question` is a required keyword-only param; state gains `question`; a `responsive` noul question asks whether the response addresses the question; **the gate lives in code**: if not responsive, every nugget scores 0.0 and overall is 0.0. Upstream's own prompt has this gate ("If the response does not address the QUESTION, score 0.0 for all criteria"); the v1 branch dropped the question entirely. |
| locomo `judge_sufficiency` | Instructions now reference `evidence_context` ("Check the response against `evidence_context` — the ground-truth evidence turns…"). v1 carried the evidence in state but said "judging only from `response`". |
| recall `overclaims` | State gains `source_messages`: the cited source message TEXT, resolved by `bench/run_recall.py` (`resolve_source_text`, POST `/workspaces/{ws}/sessions/{cid}/messages/list`) and attached to the original conclusion dicts. v1 passed bare `source_message_ids`. Best-effort: unresolved sources leave the run unchanged and are listed in the report. |
| longmem `judge_contains` | QA triple unchanged (already self-contained); now under the same budget discipline as everything else. |

## 2. Token budgeting, never silent truncation

`bench/budget.py`: `estimate_server_tokens` counts the JSON-serialized
state + question instructions/criteria + the SystemOne template
overhead (`57 + 79` per question, verified against the clef server's
own accounting). Counting uses the real clef tokenizer when
`HONCHOBENCH_CLEF_TOKENIZER_JSON` points at `tokenizer.json`
(Jundot/clef-flash-oQ4e); otherwise a conservative `ceil(chars/4)`
fallback flagged `exact=False` — budgets are still enforced on it.

`check_budget` runs inside `decisions.ask()` — the single POST path,
so every judge (including recall) is gated. Over budget raises
`JudgeSkipped`, a **terminal** outcome: the row is never sent, never
scored 0, and is counted in the report (`bench/reports.py` surfaces
"judge skips (over budget, terminal — not scored 0)").

**Budget cap (open question — see below).** Default
`HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS = 16128` (16,384 server wall
minus a 256-token margin). Clef's router caps the STATE at 14,248
real tokens; the bench cap counts the question envelope too, so for a
1-question bench judge it is looser than clef's. The binding
constraint is the same 16,384 wall and the skip makes either cap
honest — but if the stricter 14,248 state cap is wanted, it is a
one-line constant change (`CLEF_STATE_TOKEN_CAP` in `bench/budget.py`).

**Skip propagation.** Recall is fully wired: a fact whose every
candidate pair skipped gets verdict `"skipped"`, `score: None`,
excluded from the recall denominator, counted as `n_skipped` /
`skipped_facts` in the rollup and `render_md`. Beam is fully wired
via `scripts/patch_honcho.py` (skip-marked verdicts, `SKIP` in the
status print, `calculate_ability_scores` excludes `score is None`
rows, `generate_json_summary` gains `skipped_questions`).
Longmem/locomo verdicts are skip-marked in the runner JSONs and
counted by `bench.reports`, but their in-runner headline-rate
aggregation does not yet exclude skips — follow-up slice.

## 3. Scoped per-run key

`scripts/bench_key.py` issues a per-run Plexus key via
`PUT /v0/management/keys/<name>` with `allowedModels` (bench aliases
+ decision model + `nomic-ai/nomic-embed-text-v1.5`, sorted, deduped)
and `expiresAt` (TTL default 24h, `HONCHOBENCH_KEY_TTL_HOURS`),
header `x-admin-key`. The admin key comes from env
`PLEXUS_ADMIN_KEY` only — never a file, never logged, never in the
repo. `scripts/launch.sh` issues the key at run start, exports it as
`PLEXUS_API_KEY`, and traps revoke on EXIT/INT/TERM. Without
`PLEXUS_ADMIN_KEY` it falls back to the static `.bench_plexus_key`
with a warning (unscoped). The secret is printed to stdout by
`bench_key.py issue` only so the launcher can capture it; `--dry-run`
redacts it. No live keys are issued during development — the path is
stubbed in tests.

## 4. Tests (the review's blind spots, fixed)

- **State assertions:** tests assert what state each judge receives
  (question in nuggets/event-order state, `evidence_context` named in
  locomo instructions, source text in recall state) — the old suite
  stubbed `_ask_sync` and never looked at the state.
- **Golden rows:** hand-labeled nugget rows in `tests/test_decisions.py`
  (`GOLDEN_NUGGETS`), including the trap row where the model scores
  the nugget 2/2 while saying the response is off-topic — the gate
  must zero it. A second test proves the set can catch a yes-man
  judge (answers yes/max to everything): it must disagree with the
  labels on at least one row, or the set has no discriminating power.
- **Budget gate:** over-budget `ask()` raises `JudgeSkipped` without
  POSTing; under-budget posts normally.
- **Skip handling:** recall tests cover all-pairs-skipped ("skipped",
  excluded from denominator), mixed skip + judged pair, rollup
  `n_skipped`, and the "Skipped facts" render.

## Deliberately left out

- **Longmem/locomo headline-rate skip exclusion** (in-runner
  aggregation). Skip-marked verdicts exist in their JSONs and are
  counted in reports; the aggregation follow-up is a separate slice.
- **Server `usage` capture in `ask()`** (recording the backend's
  reported token counts per judge call). Budgeting is estimate-based
  for now; usage capture is the verification follow-up.
- **Trace-collection wiring.** Whether bench traffic lands in Plexus
  traces is a gateway-side question; this branch does not change it.
- **Trace-style question sets per row.** Bench keeps its 1–2
  questions per row; the clef 14-question set is the whole-trace
  analogue, not a per-row target. If a row ever needs the full
  trace-style treatment, that is a design fork for Gwyneth.

## Open questions for Gwyneth

1. **14,248 vs 16,128** — the budget cap. Stricter state-token cap
   (clef's router number) or the looser server-input cap (this
   branch's default)? One-line change either way.
2. **Trace collection** — should bench runs be flagged/collected as
   Plexus traces so the clef pipeline can judge bench rows the same
   way it judges production traces? Gateway-side, needs her call.
