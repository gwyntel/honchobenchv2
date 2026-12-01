#!/usr/bin/env bash
# 文言：啟動 HonchoBench，嚴格依次；甲別名起不來即止，不耗後二。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1            # repo root

LOG="${1:-bench-run.log}"                     # 文言：日誌可指名，launch-2 以此別之。
# 文言：鑰有二途。管鑰在環境者，按次發限鑰（僅限本輪別名＋判官＋嵌入），
# 輪終即廢；管鑰不在者，退回靜態 .bench_plexus_key（不限域），並明言之。
# 管鑰與限鑰皆不落文件、不入日誌。
if [ -n "${PLEXUS_ADMIN_KEY:-}" ]; then
  KEY_NAME="honchobench-$(date +%Y%m%d-%H%M%S)"
  DECISION_MODEL="${HONCHOBENCH_DECISION_MODEL:-cloudflare/clef-flash}"
  ALIASES="${HONCHOBENCH_ALIASES:-honcho-bench-A,honcho-bench-B,honcho-bench-C}"
  MODELS="$ALIASES,$DECISION_MODEL,nomic-ai/nomic-embed-text-v1.5"
  KEY="$(python3 scripts/bench_key.py issue --name "$KEY_NAME" --models "$MODELS" --ttl-hours "${HONCHOBENCH_KEY_TTL_HOURS:-24}")" \
    || { echo "ERROR: per-run key issuance failed" >&2; exit 1; }
  [ -n "$KEY" ] || { echo "ERROR: per-run key issuance returned empty" >&2; exit 1; }
  trap 'python3 scripts/bench_key.py revoke --name "$KEY_NAME" >/dev/null 2>&1' EXIT INT TERM
  echo "per-run scoped key $KEY_NAME issued (aliases + judge + embeddings, TTL ${HONCHOBENCH_KEY_TTL_HOURS:-24}h)"
else
  echo "WARNING: PLEXUS_ADMIN_KEY unset — falling back to static .bench_plexus_key (unscoped key)" >&2
  [ -f .bench_plexus_key ] || { echo "ERROR: .bench_plexus_key missing — create it with your dedicated Plexus bench key (or run setup_db.sh with BENCH_API_KEY set)" >&2; exit 1; }
  KEY="$(cat .bench_plexus_key)"
  [ -n "$KEY" ] || { echo "ERROR: .bench_plexus_key is empty" >&2; exit 1; }
fi
export PLEXUS_API_KEY="$KEY"
export OPENAI_API_KEY="$KEY"
export LLM_OPENAI_COMPATIBLE_API_KEY="$KEY"
export LLM_OPENAI_COMPATIBLE_BASE_URL="https://plexus.nebulosa-bass.ts.net/v1"
# 判官皆決策模型，非對話模型。
export HONCHOBENCH_DECISION_MODEL="${HONCHOBENCH_DECISION_MODEL:-cloudflare/clef-flash}"
export HONCHOBENCH_ALIASES="${HONCHOBENCH_ALIASES:-honcho-bench-A,honcho-bench-B,honcho-bench-C}"
export HONCHOBENCH_RUN_PAID=1
export HONCHOBENCH_BASE_URL="https://plexus.nebulosa-bass.ts.net/v1"
[ -n "${HONCHOBENCH_LIMIT:-}" ] && export HONCHOBENCH_LIMIT
[ -n "${HONCHOBENCH_RUNNERS:-}" ] && export HONCHOBENCH_RUNNERS
unset BENCH_API_KEY

docker compose version >/dev/null 2>&1 || { echo "docker compose v2 plugin missing"; exit 1; }
# 文言：setup 容器與 harness 爭 5433/6379，先除之。
docker rm -f honcho-bench-db honcho-bench-redis >/dev/null 2>&1 || true
python3 scripts/patch_honcho.py _vendor/honcho --strict || exit 1

mkdir -p reports
rm -f "reports/${HONCHOBENCH_ALIASES%%,*}/raw.json"
setsid python3 -m bench.run > "$LOG" 2>&1 &
BENCH=$!
while kill -0 "$BENCH" 2>/dev/null; do
  if [ -f "reports/${HONCHOBENCH_ALIASES%%,*}/raw.json" ]; then
    if python3 -c "import json;d=json.load(open('reports/${HONCHOBENCH_ALIASES%%,*}/raw.json'));raise SystemExit(0 if d.get('start')=='ok' else 2)" 2>/dev/null; then
      echo "$(date -Is) first alias started ok — guard released"
    else
      echo "$(date -Is) FAILFAST: first alias did not start — killing tree"
      kill -TERM -"$BENCH" 2>/dev/null; sleep 5; kill -KILL -"$BENCH" 2>/dev/null
      exit 3
    fi
    break
  fi
  sleep 20
done
wait "$BENCH"; echo "$(date -Is) bench exited rc=$?"
