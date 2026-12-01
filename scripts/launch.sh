#!/usr/bin/env bash
# 文言：啟動 HonchoBench，嚴格依次；甲別名起不來即止，不耗後二。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1            # repo root

# Bench python: repo .venv with tokenizers (created on first run), or
# $HONCHOBENCH_PYTHON. Fails hard if no python with tokenizers is
# available — exact token counting, never a silent chars/4 fallback.
source "$(dirname "$0")/ensure_bench_python.sh" || exit 1

LOG="${1:-bench-run.log}"                     # 文言：日誌可指名，launch-2 以此別之。
# 文言：鑰有二途。管鑰在環境者，按次發限鑰（僅限本輪別名＋判官＋嵌入），
# 輪終即廢；管鑰不在者，退回靜態 .bench_plexus_key（不限域），並明言之。
# 管鑰與限鑰皆不落文件、不入日誌。
if [ -n "${PLEXUS_ADMIN_KEY:-}" ]; then
  # 文言：管鑰之基，自成其變；決策之基帶 /v1，勿使廢鑰誤投其途。
  export HONCHOBENCH_MANAGEMENT_URL="${HONCHOBENCH_MANAGEMENT_URL:-https://plexus.nebulosa-bass.ts.net}"
  # 文言：名須唯一。秒級之名，兩啟同秒則相奪（後發者覆先發者之鑰，
  # 先發者之廢鑰又殺後發者之鑰）；故綴進程號與隨數。
  KEY_NAME="honchobench-$(date +%Y%m%d-%H%M%S)-$$-$RANDOM"
  DECISION_MODEL="${HONCHOBENCH_DECISION_MODEL:-cloudflare/clef-flash}"
  ALIASES="${HONCHOBENCH_ALIASES:-honcho-bench-A,honcho-bench-B,honcho-bench-C}"
  MODELS="$ALIASES,$DECISION_MODEL,nomic-ai/nomic-embed-text-v1.5"
  KEY="$("$BENCH_PY" scripts/bench_key.py issue --name "$KEY_NAME" --models "$MODELS" --ttl-hours "${HONCHOBENCH_KEY_TTL_HOURS:-24}")" \
    || { echo "ERROR: per-run key issuance failed" >&2; exit 1; }
  [ -n "$KEY" ] || { echo "ERROR: per-run key issuance returned empty" >&2; exit 1; }
  # 文言：出則先止判事之程組（免其持死鑰而四百零一竟輪），後廢其鑰；
  # 廢鑰之錯，勿掩之——靜默之廢鑰失敗，即鑰之洩也。
  cleanup() {
    if [ -n "${BENCH:-}" ] && kill -0 "$BENCH" 2>/dev/null; then
      kill -TERM -"$BENCH" 2>/dev/null; sleep 5; kill -KILL -"$BENCH" 2>/dev/null || true
    fi
    "$BENCH_PY" scripts/bench_key.py revoke --name "$KEY_NAME"
  }
  trap cleanup EXIT INT TERM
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
"$BENCH_PY" scripts/patch_honcho.py _vendor/honcho --strict || exit 1

mkdir -p reports
rm -f "reports/${HONCHOBENCH_ALIASES%%,*}/raw.json"
setsid "$BENCH_PY" -m bench.run > "$LOG" 2>&1 &
BENCH=$!
while kill -0 "$BENCH" 2>/dev/null; do
  if [ -f "reports/${HONCHOBENCH_ALIASES%%,*}/raw.json" ]; then
    if "$BENCH_PY" -c "import json;d=json.load(open('reports/${HONCHOBENCH_ALIASES%%,*}/raw.json'));raise SystemExit(0 if d.get('start')=='ok' else 2)" 2>/dev/null; then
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
