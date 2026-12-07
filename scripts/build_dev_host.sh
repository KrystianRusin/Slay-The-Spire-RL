#!/usr/bin/env bash
# Build the headless host from a local sts2-cli checkout, for trying fixes to
# it without touching the host training uses.
#
#   scripts/build_dev_host.sh [path to sts2-cli checkout]   (default ~/repos/sts2-cli-fix)
#
# The build goes to run/sts2-host-dev. Run anything against it by setting
# STS2_HOST_DIR, e.g. the random bot:
#
#   STS2_HOST_DIR=./run/sts2-host-dev docker compose up sts2-random
#
# Training always uses run/sts2-host (scripts/train.sh pins it).
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=$(realpath "${1:-$HOME/repos/sts2-cli-fix}")
[[ -f "$SRC/setup.sh" ]] || { echo "No sts2-cli checkout at $SRC" >&2; exit 1; }
mkdir -p run/sts2-host-dev

docker compose build -q sts2-build
STS2_HOST_DIR=./run/sts2-host-dev docker compose run --rm --name sts2-build-dev \
  -v "$SRC":/src-local:ro -e STS2_CLI_SRC=/src-local sts2-build
