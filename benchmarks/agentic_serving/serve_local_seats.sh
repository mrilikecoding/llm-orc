#!/bin/zsh
# Start the serve for a local-seats baseline: the serving project exactly as
# committed, an empty global config, and nothing from the working tree's
# untracked files.
#
# Usage: benchmarks/agentic_serving/serve_local_seats.sh <base-dir>
#   [SERVE_PORT=8765] [SERVE_BACKEND_PORT=8080]
#
# Runs in the foreground; start it detached and stop it with SIGINT.
#
# WHY not `llm-orc serve` from the checkout: a checkout's untracked
# `.llm-orc/profiles/*.local.yaml` are operator overrides, and they re-seat
# tiers on hosted models. A row taken that way measures a different system
# from the earlier local rows, and nothing in the row would say so. Here the
# serving project is `git archive HEAD .llm-orc` (tracked files only), served
# as the packaged tier from an empty directory, with XDG config and state
# dirs under <base-dir> so no global override can re-seat a tier either.
#
# Written under <base-dir>: commit.txt (the commit and whether the tree was
# dirty: the ENGINE runs from the working tree, so a dirty tree is recorded,
# not hidden), serving-project/, config/, state/ (turn trace, router preset),
# serve.log is the caller's to redirect.
#
# After it is healthy, check the seats before measuring anything:
#   benchmarks/agentic_serving/seats_check.sh [SERVE_PORT]
set -u
BASE=${1:?usage: serve_local_seats.sh <base-dir>}
BASE=${BASE:A}
PORT=${SERVE_PORT:-8765}
BACKEND=${SERVE_BACKEND_PORT:-8080}
SRCROOT=${0:A:h:h:h}

mkdir -p "$BASE"/{cwd,config,xdg-state,state,serving-project}
[[ -z "$(ls -A "$BASE/serving-project" 2>/dev/null)" ]] \
  || { echo "refusing to reuse a base dir that already holds a serving project: $BASE"; exit 1; }
git -C "$SRCROOT" archive HEAD .llm-orc | tar -x -C "$BASE/serving-project" \
  || { echo "could not export the committed serving project"; exit 1; }
{
  echo "commit $(git -C "$SRCROOT" rev-parse HEAD)"
  echo "dirty $(git -C "$SRCROOT" status --porcelain --untracked-files=no | wc -l | tr -d ' ')"
  echo "started $(date -u +%FT%TZ)"
} > "$BASE/commit.txt"

cd "$BASE/cwd"
XDG_CONFIG_HOME="$BASE/config" XDG_STATE_HOME="$BASE/xdg-state" \
LLM_ORC_SERVING_PROJECT_DIR="$BASE/serving-project/.llm-orc" \
  exec uv run --project "$SRCROOT" llm-orc serve \
    --port "$PORT" --backend-port "$BACKEND" --state-dir "$BASE/state"
