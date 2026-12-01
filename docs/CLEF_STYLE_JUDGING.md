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
overhead. Counting uses the REAL tokenizer of the model serving the
row — one tokenizer per judge model, never a single tokenizer for
both:

| Judge model | Tokenizer | Server formula |
|---|---|---|
| clef-flash (`Jundot/clef-flash-oQ4e`, qwen3_5, 248,044 vocab) | its OWN `tokenizer.json` (`HONCHOBENCH_CLEF_TOKENIZER_JSON`) — NOT the public Qwen3-8B tokenizer, which disagrees by 2.5% on real text | state once + 57 + 79/question |
| Rune (`Surogate/Rune-26B-A4B`, Gemma 4) | Gemma 4 `tokenizer.json` (`HONCHOBENCH_RUNE_TOKENIZER_JSON`, e.g. from `mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit`) | state once PER question + 48/question, no base |

The two tokenizers disagree on real text (code sample: 150 clef vs 160
Gemma; emoji: 120 vs 50), and the formulas diverge with question
count — a Rune row budgeted on the clef tokenizer/formula would be
wrong by far more than the margin. `decisions.ask()` resolves the
judge model first, then budgets with that model's profile. If a
profile's tokenizer file is missing or unloadable, the row is budgeted
on the conservative chars fallback AND a one-time warning is emitted
(louder when the env var is set but unloadable) — never silently on
the wrong tokenizer. The fallback counts ASCII at `ceil(chars/4)` and
every non-ASCII char as a full token (CJK/emoji run ~1 char/token, so
plain chars/4 would undercount them up to 4x). The bench python always
has the `tokenizers` package: `scripts/launch.sh` sources
`scripts/ensure_bench_python.sh` first, which uses `$HONCHOBENCH_PYTHON`
if set, else a repo-local `.venv` bootstrapped from `requirements.txt`
(`tokenizers==0.23.3`), and fails hard if no python with `tokenizers`
is available — a real run never silently budgets on the fallback.

`check_budget` runs inside `decisions.ask()` — the single POST path,
so every judge (including recall) is gated. Over budget raises
`JudgeSkipped`, a **terminal** outcome: the row is never sent, never
scored 0, and is counted in the report (`bench/reports.py` surfaces
"judge skips (over budget, terminal — not scored 0)").

**Budget cap — resolved.** Default
`HONCHOBENCH_JUDGE_MAX_INPUT_TOKENS = 14248` (the clef router's
14,248 state cap, now the enforced default in `check_budget` —
`CLEF_STATE_TOKEN_CAP` used to be dead code while the cap was 16,128;
PR #2 review item #4). For clef, 14,248 + the 14-question envelope
(~2,008) lands just under the 16,384 wall; for Rune the same number
is stricter than the wall needs (Rune's server has no 16k wall — its
usage grows with the question count) but safe. Override with the env
var.

**Skip propagation.** Recall is fully wired: a fact whose every
candidate pair skipped gets verdict `"skipped"`, `score: None`,
excluded from the recall denominator, counted as `n_skipped` /
`skipped_facts` in the rollup and `render_md`. Beam is fully wired
via `scripts/patch_honcho.py` (skip-marked verdicts, `SKIP` in the
status print, `calculate_ability_scores` excludes `score is None`
rows, `generate_json_summary` gains `skipped_questions`, and a
fully-skipped conversation's `overall_score` is `None` — never 0.0 —
excluded from the headline `overall_average_score`, which is `None`
when nothing was judged at all). Recall source resolution paginates
Honcho's `messages/list` (50/page by default, max 100) and reports
resolved/unresolved counts instead of all-or-nothing.
Longmem/locomo verdicts are skip-marked in the runner JSONs and
counted by `bench.reports`, but their in-runner headline-rate
aggregation does not yet exclude skips — follow-up slice.

## 3. Scoped per-run key

`scripts/bench_key.py` issues a per-run Plexus key via
`PUT /v0/management/keys/<name>` with `allowedModels` (bench aliases
+ decision model + `nomic-ai/nomic-embed-text-v1.5`, sorted, deduped),
`allowRawPassthrough: false` (set explicitly — verified live
2026-12-01 on the existing `clef-flash` key record, which carries
`false`, so the scoping cannot be bypassed via raw passthrough), and
`expiresInMinutes` (TTL default 24h, `HONCHOBENCH_KEY_TTL_HOURS` — a
relative expiry; the live route rejects an absolute `expiresAt`),
header `x-admin-key`. Key names are validated against
`^[A-Za-z0-9._-]+$` (the name lands in a URL path) and `--ttl-hours`
must be > 0. The management API lives at the gateway ROOT — its base
comes from `HONCHOBENCH_MANAGEMENT_URL` (default the gateway root);
if only the `/v1` decisions base is set, a trailing `/v1` is stripped,
so issue AND revoke hit `…/v0/management/keys/<name>` (a `/v1` base
used to send revokes to `…/v1/v0/…`, 404, silently swallowed — review
item #1). The admin key comes from env
`PLEXUS_ADMIN_KEY` only — never a file, never logged, never in the
repo. `scripts/launch.sh` issues the key at run start (name
`honchobench-<ts>-<pid>-<random>`, unique per launch), exports it as
`PLEXUS_API_KEY`, and traps revoke on EXIT/INT/TERM — the trap kills
the bench process group FIRST (so a Ctrl-C run does not 401 its way
through on a dead key) and no longer discards revoke stderr, so a
failed revoke is visible instead of a silent leak. Without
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
- **Per-model tokenizers** (`tests/test_budget.py`): a clef row counts
  with the Qwen3.5 file and a Rune row with the Gemma 4 file (fake
  `tokenizers` module proves selection picks the right file per
  model); the Rune estimate multiplies the state per question while
  clef counts it once; real-file tests (skipped unless both genuine
  `tokenizer.json` files and the `tokenizers` package are present)
  assert the two tokenizers disagree on real text (code sample 150
  clef vs 160 Gemma; emoji 120 vs 50). The chars fallback counts
  non-ASCII at 1 char/token and warns once (louder when the env var
  is set but unloadable).
- **Scoped keys** (`tests/test_bench_key.py`): name validation,
  non-positive TTL rejection, the `/v1` management-base strip for
  both issue and revoke, the dedicated management URL winning, and
  `allowRawPassthrough: false` in the issue payload. The monkeypatched
  `_urlopen` seam is restored in `tearDown`.
- **Patcher** (`tests/test_patch_honcho.py`): applies all patch blocks
  to a fixture tree built from the PATCHES table and runs `--strict`
  (idempotent), and — when the pinned tree is present — asserts every
  old-string still matches `plastic-labs/honcho@2addbf62` and that
  `--strict` passes on a fresh copy with all patched files compiling.
- **Recall source resolution** (`tests/test_run_recall.py`): paginated
  `messages/list` (two offset pages), unresolved-count reporting, the
  plain-list shape, and list-request failure.
- **Reports** (`tests/test_reports.py`): `count_skipped_verdicts`
  pinned against a real beam JSON shape — one skipped row counts
  exactly once.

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

1. **Trace collection** — should bench runs be flagged/collected as
   Plexus traces so the clef pipeline can judge bench rows the same
   way it judges production traces? Gateway-side, needs her call.
