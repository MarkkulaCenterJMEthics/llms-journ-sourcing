#!/usr/bin/env bash
# One tier of the v62 benchmark, start to finish, in one command (BENCHMARK_RUN_v62.md):
#   stage 1 (151 shorter stories) -> stage 2 (14 long stories) -> variance runs 2 and 3
#   (the 32 stories in benchmarking/GT data/variance-subset.csv).
#
#   nohup ./run_benchmark.sh small    > llm_results/v62_benchmark/run_small.log 2>&1 &
#   nohup ./run_benchmark.sh flagship > llm_results/v62_benchmark/run_flagship.log 2>&1 &
#
# Start it with nohup (as above) so it keeps running when the terminal or Claude Code
# closes. On a Mac it keeps the machine awake (caffeinate) while it runs -- keep it
# plugged in, lid open. It also starts the live status watcher (run_status.py), which
# pushes STATUS.md to the branch run-status every 10 minutes for anyone to check.
#
# Each stage is run up to 3 times (5 minutes apart) until every story x model CSV exists:
# finished stories are skipped, FAILED / NO_ROWS / TRUNCATED ones are retried. After a
# reboot or a long internet outage, run the same command again: it continues where it
# stopped. Note: --budget is a cap per pass, so a retry pass can spend up to its cap again
# (in practice retries cost little -- watch the spend in STATUS.md).
#
# Test overrides (environment): OUT_ROOT (output folder), MODELS (tags instead of the tier),
# STORIES (story numbers instead of --all and the variance subset), STATUS_BRANCH,
# STATUS_PUSH=0 (no pushes), PASS_WAIT (seconds between passes, default 300).
set -u
cd "$(dirname "$0")"

TIER="${1:-}"
case "$TIER" in
  small)    B1=30;  B2=15; B3=20 ;;
  flagship) B1=130; B2=60; B3=80 ;;
  *) echo "usage: $0 small|flagship"; exit 2 ;;
esac
OUT="${OUT_ROOT:-llm_results/v62_benchmark}"
BRANCH="${STATUS_BRANCH:-run-status}"
WAIT="${PASS_WAIT:-300}"
mkdir -p "$OUT"
if [ -n "${MODELS:-}" ]; then SEL="--models $MODELS"; else SEL="--tier $TIER"; fi
if [ -n "${STORIES:-}" ]; then
  ALL="--stories $STORIES"; VAR="$STORIES"
else
  ALL="--all"; VAR=$(tail -n +2 "benchmarking/GT data/variance-subset.csv" | tr '\n' ' ')
fi
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

# keep the Mac awake while this script runs
if command -v caffeinate >/dev/null 2>&1; then caffeinate -is -w $$ & fi

# live status watcher (one per output folder)
PIDFILE="$OUT/.status_watch.pid"
STARTED_WATCHER=0
if ! { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }; then
  if [ "${STATUS_PUSH:-1}" = "1" ]; then PUSH="--push --branch $BRANCH"; else PUSH=""; fi
  nohup python run_status.py --out-root "$OUT" --watch 10 $PUSH >> "$OUT/status_watch.log" 2>&1 &
  echo $! > "$PIDFILE"; STARTED_WATCHER=1
  if [ -n "$PUSH" ]; then log "status watcher started (pid $(cat "$PIDFILE")), pushing to branch $BRANCH"; else log "status watcher started (pid $(cat "$PIDFILE")), no pushes"; fi
fi

stage() {  # stage <name> <budget> <run_v62 selection args...>
  local name=$1 budget=$2; shift 2
  for pass in 1 2 3; do
    local missing
    missing=$(python run_v62.py $SEL --out-root "$OUT" "$@" --missing | awk '/^MISSING/{print $2}')
    if [ "${missing:-1}" = "0" ]; then log "stage $name: complete"; return 0; fi
    if [ "$pass" -gt 1 ]; then log "stage $name: $missing still missing, waiting ${WAIT}s before pass $pass"; sleep "$WAIT"; fi
    log "stage $name: pass $pass ($missing to do)"
    python run_v62.py $SEL --out-root "$OUT" "$@" --budget "$budget"
  done
  missing=$(python run_v62.py $SEL --out-root "$OUT" "$@" --missing | awk '/^MISSING/{print $2}')
  log "stage $name: done after 3 passes, $missing still missing (see usage_log.csv; re-run this script to retry)"
}

log "tier $TIER: start (output $OUT)"
stage "${TIER}-1 (shorter stories)" "$B1" $ALL --max-chars 15000 --order shortest
stage "${TIER}-2 (long stories)"    "$B2" $ALL --min-chars 15001
stage "${TIER}-3 (variance runs)"   "$B3" --stories $VAR --runs 2 3
log "tier $TIER: finished"

if [ "${STATUS_PUSH:-1}" = "1" ]; then
  python run_status.py --out-root "$OUT" --push --branch "$BRANCH" >/dev/null 2>&1 && log "final status pushed to $BRANCH"
else
  python run_status.py --out-root "$OUT" >/dev/null 2>&1
fi
if [ "$STARTED_WATCHER" = "1" ]; then kill "$(cat "$PIDFILE")" 2>/dev/null; rm -f "$PIDFILE"; log "status watcher stopped"; fi
