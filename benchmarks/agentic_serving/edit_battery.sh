#!/bin/zsh
# The edit battery: independent single-turn edit asks against a small existing
# repository, through real OpenCode, each judged by a hidden test.
#
# Usage:
#   EDIT_OUT=/path/to/new-out-dir [EDIT_MODEL=llm-orc/agentic] \
#     [EDIT_TIMEOUT=780] [EDIT_ASKS="a c f"] [EDIT_DRY_RUN=1] \
#     [EDIT_PYTHON="uv run python"] [EDIT_PYTEST="python -m pytest"] \
#     [EDIT_CLIENT_CMD="/path/to/client-wrapper"] \
#     benchmarks/agentic_serving/edit_battery.sh
#
#   EDIT_ASKS picks asks by id, in order (default: every ask in the manifest, a to w, then x, y, z, aa to ae, af to am).
#   EDIT_DRY_RUN=1 does everything except call the client: it builds each
#   ask's repository, checks the seed, writes the ask and a workspace copy,
#   and marks the run as dry so the scorer reports ERROR for it.
#   EDIT_CLIENT_CMD names another client: a command run in the ask's
#   repository as `<command> <model> <ask text>`, which must print the event
#   stream the scorer reads (`opencode run --format json` events: a
#   `{"type": "text", "part": {"text": ...}}` line per reply part and a
#   `{"type": "tool_use", "part": {"tool": ..., "callID": ...}}` line per tool
#   call). Unset, the client is `opencode run`. meta.json records which.
#
# Each ask is independent: a fresh git repository is built from the seed (the
# seed directory plus, for the bug-fix ask, its patch), the seed's own suite is
# checked in a throwaway copy (green; or red in exactly the planted test), and
# one `opencode run` in a fresh session is made. Nothing carries from one ask
# to the next, because no directory is reused. The oracle never runs here and
# never in the live repository: the scorer runs it later, in a copy.
#
# Output per ask <id>, under $EDIT_OUT/ask-<id>/:
#   ask.txt        the exact text sent
#   turn.jsonl     raw `opencode run --format json` events
#   turn.err       the client's stderr
#   repo/          the live repository the client worked in (with .git)
#   workspace/     a copy of the result without .git, what the scorer reads
#   meta.json      exit code, wall seconds, model, seed commit, dry_run
# and $EDIT_OUT/asks.txt (the asks this run was told to do) and exits.tsv.
#
# Score a finished run:
#   python -m benchmarks.agentic_serving.edit_score score $EDIT_OUT
#
# Preconditions: as probe_battery.sh's (a serve with recorded seats; run
# detached with the sandbox off; GNU `timeout` on PATH), unless EDIT_DRY_RUN.
set -u
OUT=${EDIT_OUT:?set EDIT_OUT to a new output dir}
OUT=${OUT:A}
MODEL=${EDIT_MODEL:-llm-orc/agentic}
TIMEOUT=${EDIT_TIMEOUT:-780}
DRY=${EDIT_DRY_RUN:-}
CLIENT=${EDIT_CLIENT_CMD:-}
SRCROOT=${0:A:h:h:h}
PY=${EDIT_PYTHON:-"uv run python"}
SCORE="${=PY} -m benchmarks.agentic_serving.edit_score"
[[ -z "$(ls -A "$OUT" 2>/dev/null)" ]] \
  || { echo "EDIT_OUT is not empty; a prior run's artifacts are evidence: $OUT"; exit 1; }
if [[ -z "$DRY" ]]; then
  command -v timeout > /dev/null || { echo "GNU timeout is not on PATH"; exit 1; }
  if [[ -n "$CLIENT" ]]; then
    client_words=(${=CLIENT})
    command -v "$client_words[1]" > /dev/null || { echo "EDIT_CLIENT_CMD is not runnable: $CLIENT"; exit 1; }
  else
    command -v opencode > /dev/null || { echo "opencode is not on PATH"; exit 1; }
  fi
fi
cd "$SRCROOT" || exit 1
ALL=$(${=SCORE} asks) || { echo "could not read the manifest"; exit 1; }
ASKS=${EDIT_ASKS:-$ALL}
for id in ${=ASKS}; do
  [[ " $ALL " == *" $id "* ]] || { echo "unknown ask id: $id (known: $ALL)"; exit 1; }
done
mkdir -p "$OUT"
print -r -- "$ASKS" > "$OUT/asks.txt"
: > "$OUT/exits.tsv"
zmodload zsh/datetime
echo "=== EDIT BATTERY START: model=$MODEL client=${CLIENT:-opencode} out=$OUT dry=${DRY:-no} ==="
for id in ${=ASKS}; do
  D="$OUT/ask-$id"
  REPO="$D/repo"
  mkdir -p "$D"
  ${=SCORE} materialize "$id" "$REPO" || { echo "ask $id: could not build the seed"; exit 1; }
  git -C "$REPO" init -q
  git -C "$REPO" add -A
  git -C "$REPO" -c user.name=battery -c user.email=battery@example.invalid \
    commit -q -m "seed" 2> /dev/null
  SEED=$(git -C "$REPO" rev-parse HEAD) || { echo "ask $id: could not commit the seed"; exit 1; }
  seed_msg=$(${=SCORE} check-seed "$id" "$REPO") \
    || { echo "ask $id: the seed is not in the state the battery needs: $seed_msg"; exit 1; }
  echo "=== ASK $id: $seed_msg ==="
  ${=SCORE} field "$id" text > "$D/ask.txt"
  p=$(cat "$D/ask.txt")
  rc=DRY
  start=$EPOCHREALTIME
  if [[ -n "$DRY" ]]; then
    : > "$D/turn.jsonl"
    : > "$D/turn.err"
  elif [[ -n "$CLIENT" ]]; then
    (cd "$REPO" && timeout "$TIMEOUT" ${=CLIENT} "$MODEL" "$p" \
      > "$D/turn.jsonl" 2> "$D/turn.err" < /dev/null)
    rc=$?
  else
    (cd "$REPO" && timeout "$TIMEOUT" opencode run --format json -m "$MODEL" "$p" \
      > "$D/turn.jsonl" 2> "$D/turn.err" < /dev/null)
    rc=$?
  fi
  wall=$(printf '%.1f' $(( EPOCHREALTIME - start )))
  mkdir -p "$D/workspace"
  (cd "$REPO" && tar -cf - --exclude=.git --exclude=__pycache__ --exclude=.pytest_cache .) \
    | (cd "$D/workspace" && tar -xf -)
  if [[ -n "$DRY" ]]; then
    printf '{"ask": "%s", "seed_commit": "%s", "model": "%s", "exit_code": null, "wall_seconds": %s, "dry_run": true}\n' \
      "$id" "$SEED" "$MODEL" "$wall" > "$D/meta.json"
  else
    printf '{"ask": "%s", "seed_commit": "%s", "model": "%s", "client": "%s", "exit_code": %s, "wall_seconds": %s, "dry_run": false}\n' \
      "$id" "$SEED" "$MODEL" "${CLIENT:-opencode}" "$rc" "$wall" > "$D/meta.json"
  fi
  printf '%s\t%s\t%s\n' "$id" "$rc" "$wall" >> "$OUT/exits.tsv"
  echo "--- ask $id exit $rc, ${wall}s ---"
done
echo "=== EDIT BATTERY DONE ==="
