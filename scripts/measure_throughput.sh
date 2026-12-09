#!/usr/bin/env bash
# Measures training throughput (env steps per second) and memory at several actor counts.
#
#   scripts/measure_throughput.sh [rounds] [actor counts...]    default: 2 rounds at 1 2 4
#
# For each count it starts a fresh coordinator and learner (its checkpoints are
# deleted) and that many actors, with full-length rounds (LEARNER_N_STEPS from
# TrainingConfig), waits for the given number of rounds after the first, then
# shuts down. The first round is skipped: it includes the games booting.
# Results are printed and saved to run/throughput/<timestamp>.txt.
#
# Env: ACTOR_INFERENCE [local] or server (also starts the inference service),
# LEARNER_N_STEPS,
# STS2_RUN_DIR [./run/throughput-stack] the stack's run folder (checkpoints
# there are deleted), MIN_FREE_GB [2]: a count is stopped if the machine's
# available memory falls below this.
set -euo pipefail
cd "$(dirname "$0")/.."

ROUNDS=${1:-2}
shift || true
COUNTS=${*:-1 2 4}
ROUND_TIMEOUT=${ROUND_TIMEOUT:-1800}  # seconds; a dead actor stalls a round forever
MIN_FREE_GB=${MIN_FREE_GB:-2}
COMPOSE=(docker compose)
export LEARNER_N_STEPS=${LEARNER_N_STEPS:-}  # empty: full rounds. Set it for a quick try.
export ACTOR_INFERENCE=${ACTOR_INFERENCE:-local}
export STS2_RUN_DIR=${STS2_RUN_DIR:-./run/throughput-stack}
SERVICES=(coordinator learner actor)
[ "$ACTOR_INFERENCE" = server ] && SERVICES+=(inference)

mkdir -p "$STS2_RUN_DIR"/{sts2-actors,sts2-learner,hall_of_fame,coordinator/rounds} run/throughput
OUT="run/throughput/$(date +%Y%m%d-%H%M%S).txt"

report() { echo "$*" | tee -a "$OUT"; }
round_lines() { docker compose logs learner 2>/dev/null | grep -o 'round for v.*' || true; }
available_gb() { awk '/MemAvailable/ { printf "%d", $2 / 1048576 }' /proc/meminfo; }

report "throughput, $ROUNDS measured round(s) per count, actor counts: $COUNTS, $(nproc) cores," \
       "inference=$ACTOR_INFERENCE"
for n in $COUNTS; do
  "${COMPOSE[@]}" down >/dev/null 2>&1 || true
  rm -rf "$STS2_RUN_DIR"/sts2-learner/checkpoints "$STS2_RUN_DIR"/coordinator/rounds/*
  NUM_ACTORS=$n "${COMPOSE[@]}" up -d "${SERVICES[@]}" >/dev/null 2>&1
  report ""
  report "== $n actor(s), started $(date +%T)"

  want=$((ROUNDS + 1))
  deadline=$((SECONDS + ROUND_TIMEOUT * want))
  lowest=$(available_gb)
  while [ "$(round_lines | wc -l)" -lt "$want" ]; do
    free=$(available_gb)
    [ "$free" -lt "$lowest" ] && lowest=$free
    if [ "$free" -lt "$MIN_FREE_GB" ]; then
      report "STOPPED: only ${free} GB of memory available"
      break
    fi
    if [ "$SECONDS" -gt "$deadline" ]; then
      report "TIMED OUT waiting for $want rounds; actor errors:"
      docker compose logs actor 2>/dev/null | grep -E "Traceback|Error" | tail -5 | tee -a "$OUT"
      break
    fi
    sleep 5
  done

  docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' | grep -E '^sts2-' | awk '
    function mb(s) { v = s + 0; if (s ~ /GiB/) v *= 1024; else if (s ~ /KiB/) v /= 1024; return v }
    { m = mb($2); total += m; if ($1 ~ /actor/) { actors += m; count++ } else printf "   %s %.0f MB\n", $1, m }
    END { if (count) printf "   actors: %.0f MB each (mean of %d), all sts2 containers: %.1f GB\n",
                            actors / count, count, total / 1024 }' | tee -a "$OUT"
  report "   lowest memory available on the machine: ${lowest} GB; swap used: $(free -g | awk '/Swap/ { print $3 }') GB"
  if [ "$ACTOR_INFERENCE" = server ]; then
    docker compose logs inference 2>/dev/null | { grep -o 'inference: .*per batch' || true; } | tail -1 | sed 's/^/   /' | tee -a "$OUT"
  fi
  round_lines | head -n "$want" | sed 's/^/   /' | tee -a "$OUT"
  # Mean over the measured rounds (all but the first).
  round_lines | head -n "$want" | tail -n +2 | awk -v n="$n" '
    { for (i = 1; i <= NF; i++) if ($(i + 1) == "steps/s") { rate += $i; count++ } }
    END { if (count) printf "   => %d actor(s): %.2f steps/s overall, %.2f per actor (mean of %d rounds)\n",
                            n, rate / count, rate / count / n, count }' | tee -a "$OUT"
  "${COMPOSE[@]}" down >/dev/null 2>&1
done
report ""
report "saved to $OUT"
