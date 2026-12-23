#!/usr/bin/env bash
# A long-running training stack that development can't disturb.
#
#   scripts/train.sh start     start (or resume) training; builds the frozen image the first time
#   scripts/train.sh update    rebuild the frozen image from the current code, then restart on it
#   scripts/train.sh stop      stop training (checkpoints are kept)
#   scripts/train.sh status    containers, and the last few training rounds
#   scripts/train.sh logs      follow the learner
#   scripts/train.sh watch     watch its newest policy play the real game (see docs/runbook.md)
#
# It's compose.yaml run as its own project (sts2-train), with:
#   STS2_TAG=train            images sts2-game:train and sts-coordinator:train, which only
#                             `update` rebuilds; dev builds retag :dev and leave these alone
#   STS2_RUN_DIR=./run/train  its own checkpoints and actor folders
#   run/train/compose.yaml    a copy of compose.yaml taken whenever the images are
#                             built, so the services always match the frozen images
#                             even while compose.yaml changes in the working tree
#   run/train/monitoring      the same for the Prometheus/Grafana config and dashboard
#   GRAFANA_PORT=3001         its dashboard, next to the dev stack's on 3000
#   PROMETHEUS_PORT=9091
# so `docker compose up --build ...` for development starts a separate stack
# (project sts2, tag dev, ./run) next to it.
#
# NUM_ACTORS [12] leaves some CPU free for development. STS2_ASCENSION [0].
# Changing NUM_ACTORS between runs is fine. In model/policy.py, the tuning
# settings (model/checkpoint.py TUNABLE: learning rate, entropy bonus, KL brake,
# clip, epochs, minibatch) can change and the run resumes, and attention_layers
# can go up (GROWABLE); changing any other
# makes the learner refuse to resume (move run/train/sts2-learner aside to
# start over).
set -euo pipefail
cd "$(dirname "$0")/.."

export STS2_TAG=train STS2_RUN_DIR=./run/train STS2_MONITORING_DIR=./run/train/monitoring
# Always the main host build, never a development one (scripts/build_dev_host.sh).
export STS2_HOST_DIR=./run/sts2-host
export GRAFANA_PORT=${GRAFANA_PORT:-3001} PROMETHEUS_PORT=${PROMETHEUS_PORT:-9091}
export NUM_ACTORS=${NUM_ACTORS:-12}
FROZEN_COMPOSE=run/train/compose.yaml
# --project-directory . keeps the relative paths in the copy (./run, build
# contexts) pointing at the repo root, as they do in the original.
COMPOSE=(docker compose -p sts2-train -f "$FROZEN_COMPOSE" --project-directory .)

# Build the frozen images from the current code, and freeze compose.yaml with them.
build_frozen() {
  mkdir -p run/train
  cp compose.yaml "$FROZEN_COMPOSE"
  rm -rf run/train/monitoring && cp -r monitoring run/train/monitoring
  "${COMPOSE[@]}" build coordinator actor learner
}

# The folders the containers mount. Made here, as you, before anything starts:
# a folder Docker has to create for a mount is owned by root, and the
# containers (running as you) then can't write to it.
mkdir -p run/train/sts2-actors run/train/sts2-learner run/train/hall_of_fame run/train/coordinator/rounds

case "${1:-}" in
  start)
    if ! docker image inspect sts2-game:train sts2-learner:train >/dev/null 2>&1 || [[ ! -f "$FROZEN_COMPOSE" ]]; then
      build_frozen
    fi
    "${COMPOSE[@]}" up -d learner actor
    echo "Training with $NUM_ACTORS actors. Follow it with: scripts/train.sh logs"
    if [[ -d run/train/monitoring ]]; then
      echo "Dashboard: http://localhost:$GRAFANA_PORT"
    fi
    ;;
  update)
    build_frozen
    "${COMPOSE[@]}" up -d learner actor
    # build_frozen replaced run/train/monitoring; Prometheus and Grafana still
    # point at the deleted folder (Grafana then fails to load the dashboard)
    # until they restart. Their history is in a volume and survives.
    "${COMPOSE[@]}" restart prometheus grafana
    ;;
  stop)
    "${COMPOSE[@]}" down
    ;;
  status)
    "${COMPOSE[@]}" ps --format '{{.Name}}  {{.Status}}' | sort -V | head -5
    echo "... $("${COMPOSE[@]}" ps -q actor | wc -l) actors"
    "${COMPOSE[@]}" logs learner 2>/dev/null | grep -E "round for|trained" | tail -4 | cut -c1-200
    ;;
  logs)
    "${COMPOSE[@]}" logs -f learner
    ;;
  watch)
    shift
    "${COMPOSE[@]}" run --rm --no-deps live "$@"
    ;;
  *)
    sed -n '2,9p' "$0"
    exit 1
    ;;
esac
