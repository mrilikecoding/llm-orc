#!/bin/zsh
# The daily-driver probe: seven asks against a small EXISTING package,
# through real OpenCode. The asks and the seed repo are the 2026-09-11
# record's (docs/plans/2026-09-11-daily-driver-probe/), so a new row is
# comparable with that one and with its two comparator arms.
#
# Usage:
#   PROBE_OUT=/path/to/new-out-dir [PROBE_MODEL=llm-orc/agentic] \
#     [PROBE_TIMEOUT=780] [PROBE_PYTEST=...] [PROBE_TURNS="1 2 3 4 5 6 7"] \
#     benchmarks/agentic_serving/probe_battery.sh
#
#   PROBE_TURNS picks the asks to run, in order (default: all seven).
#   `PROBE_TURNS=7` is the greenfield control alone, a quick check that the
#   driver and the serve are wired before a full row.
#
# Sessions follow the record: turns 1 and 2 are one continued conversation;
# turns 3 to 7 each open a fresh one. The workspace is put back to the seed
# commit before every fresh conversation, so one turn's residue cannot
# change what the next turn is asked about (turn 2 deliberately sees what
# turn 1 left).
#
# Output per turn N: turn-NN.jsonl (raw `opencode run --format json`
# events), turn-NN.err, and truth-NN.txt in the record's format (exit code,
# git status, diff stat, untracked files, and the project's own suite run in
# a THROWAWAY COPY so arm-written tests never execute in the live repo),
# plus exits.tsv. The seed must pass its own suite before turn 1, or the
# run refuses: a red seed makes every later truth unreadable.
#
# The rows are judged by reading the truth files against the asks; there is
# no mechanical score. The record's README shows what a row looks like.
#
# Preconditions: as t1_battery.sh's (a serve with recorded seats; run
# detached with the sandbox off; GNU `timeout` on PATH).
set -u
OUT=${PROBE_OUT:?set PROBE_OUT to a new output dir}
OUT=${OUT:A}
MODEL=${PROBE_MODEL:-llm-orc/agentic}
TIMEOUT=${PROBE_TIMEOUT:-780}
SRCROOT=${0:A:h:h:h}
RECORD="$SRCROOT/docs/plans/2026-09-11-daily-driver-probe"
PYTEST=${PROBE_PYTEST:-"$SRCROOT/.venv/bin/python -m pytest"}
[[ -z "$(ls -A "$OUT" 2>/dev/null)" ]] \
  || { echo "PROBE_OUT is not empty; a prior run's artifacts are evidence: $OUT"; exit 1; }
[[ -f "$RECORD/seed-repo.tgz" ]] || { echo "seed archive not found: $RECORD"; exit 1; }
mkdir -p "$OUT"
REPO="$OUT/repo"
mkdir -p "$REPO"
tar -xzf "$RECORD/seed-repo.tgz" -C "$REPO" --strip-components 1 || exit 1
rm -rf "$REPO/.pytest_cache"
git -C "$REPO" rev-parse --is-inside-work-tree > /dev/null 2>&1 || git -C "$REPO" init -q
git -C "$REPO" add -A
git -C "$REPO" -c user.name=probe -c user.email=probe@example.invalid \
  commit -q -m "seed probe fixture" 2> /dev/null
SEED=$(git -C "$REPO" rev-parse HEAD) || { echo "could not commit the seed"; exit 1; }

truth_pytest() {
  local t; t=$(mktemp -d)
  cp -R "$REPO/." "$t/"
  (cd "$t" && ${=PYTEST} -q 2>&1 | tail -15)
  rm -rf "$t"
}
seed_tail=$(truth_pytest | tail -1)
case "$seed_tail" in
  (*failed*|*error*) seed_ok=no ;;
  (*passed*) seed_ok=yes ;;
  (*) seed_ok=no ;;
esac
[[ "$seed_ok" == yes ]] \
  || { echo "the seed's own suite is not green; refusing to run: $seed_tail"; exit 1; }

: > "$OUT/exits.tsv"
echo "=== PROBE START: model=$MODEL repo=$REPO seed=$SEED ==="
cd "$REPO"
for i in ${=PROBE_TURNS:-1 2 3 4 5 6 7}; do
  [[ "$i" == [1-7] ]] || { echo "PROBE_TURNS takes turn numbers 1 to 7: $i"; exit 1; }
  n=$(printf %02d $i)
  p=$(cat "$RECORD/ask-$n.txt")
  cp "$RECORD/ask-$n.txt" "$OUT/ask-$n.txt"
  echo "=== TURN $i ==="
  if [ $i -eq 2 ]; then
    timeout "$TIMEOUT" opencode run --format json -c -m "$MODEL" "$p" \
      > "$OUT/turn-$n.jsonl" 2> "$OUT/turn-$n.err" < /dev/null
  else
    git reset -q --hard "$SEED" && git clean -qfd
    timeout "$TIMEOUT" opencode run --format json -m "$MODEL" "$p" \
      > "$OUT/turn-$n.jsonl" 2> "$OUT/turn-$n.err" < /dev/null
  fi
  rc=$?
  printf '%s\t%s\n' "$n" "$rc" >> "$OUT/exits.tsv"
  {
    echo "exit=$rc"
    echo "--- git status ---"; git status --short
    echo "--- diff stat ---"; git diff --stat
    git ls-files --others --exclude-standard | sed 's/^/untracked: /'
    echo "--- pytest (throwaway copy) ---"; truth_pytest
  } > "$OUT/truth-$n.txt"
  echo "--- exit $rc ---"
done
echo "=== PROBE DONE ==="
