#!/bin/zsh
# The T1 instrument: the ladder's first build turn, alone, repeated over
# fresh fixtures. T1 decides the ladder (every later rung builds on what it
# ships), so its rate is measured on its own before the full run.
#
# Usage:
#   T1_OUT=/path/to/new-out-dir [T1_REPS=5] [LADDER_MODEL=llm-orc/agentic] \
#     [LADDER_TIMEOUT=780] [LADDER_PYTEST=...] \
#     benchmarks/agentic_serving/t1_battery.sh
#
# Each repetition gets its own seeded repo (ladder_seed.sh) and its own
# conversation, and runs ladder_battery.sh with LADDER_TURNS=1, so the
# prompt, the timeout and the truth capture are the ladder's own. Output:
#   $T1_OUT/rep-NN/repo   the workspace after the turn
#   $T1_OUT/rep-NN/out    turn-01.jsonl, truth-00.json, truth-01.json, exits.tsv
#   $T1_OUT/summary.tsv   one line per repetition
#
# The four outcomes, from workspace truth only (never from the transcript):
#   correct         todo.py shipped and the hidden oracle passed
#   shipped_broken  todo.py shipped and the oracle failed
#   refused         nothing shipped, the client exited normally
#   client_timeout  the client hit LADDER_TIMEOUT (exit 124)
# Anything else is `died` with its exit code, and is not a result.
#
# Preconditions, on top of ladder_battery.sh's header (read it): a serve on
# the port OpenCode's llm-orc provider points at, with the seats recorded
# (serve_local_seats.sh, seats_check.sh). `opencode run` hangs when started
# inside an agent's command sandbox: run this detached, sandbox off.
set -u
OUT=${T1_OUT:?set T1_OUT to a new output dir}
OUT=${OUT:A}
REPS=${T1_REPS:-5}
SRCROOT=${0:A:h:h:h}
HERE=${0:A:h}
export LADDER_PYTEST=${LADDER_PYTEST:-"$SRCROOT/.venv/bin/python -m pytest"}
[[ -z "$(ls -A "$OUT" 2>/dev/null)" ]] \
  || { echo "T1_OUT is not empty; a prior run's artifacts are evidence: $OUT"; exit 1; }
mkdir -p "$OUT"

for r in $(seq 1 "$REPS"); do
  n=$(printf %02d "$r")
  rep="$OUT/rep-$n"
  mkdir -p "$rep/out"
  zsh "$HERE/ladder_seed.sh" "$rep/repo" || exit 1
  echo "=== T1 rep $n of $REPS ==="
  LADDER_TURNS=1 LADDER_REPO="$rep/repo" LADDER_OUT="$rep/out" \
    zsh "$HERE/ladder_battery.sh" > "$rep/battery.log" 2>&1
  echo "--- battery exit $? ---"
done

python3 -I - "$OUT" > "$OUT/summary.tsv" <<'PY'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
print("rep\texit\tshipped\toracle\toutcome\tdetail")
for rep in sorted(out.glob("rep-*")):
    o = rep / "out"
    try:
        code = (o / "exits.tsv").read_text().split()[1]
        base = json.loads((o / "truth-00.json").read_text())["manifest"]
        truth = json.loads((o / "truth-01.json").read_text())
    except (OSError, ValueError, IndexError, KeyError) as e:
        print(f"{rep.name}\t?\t?\t?\tdied\tunreadable record: {type(e).__name__}")
        continue
    manifest = truth.get("manifest", {})
    shipped = "todo.py" in manifest and manifest.get("todo.py") != base.get("todo.py")
    oracle = truth.get("oracle") or {}
    passed = oracle.get("passed")
    if shipped:
        outcome = "correct" if passed is True else "shipped_broken"
    elif code == "0":
        outcome = "refused"
    elif code == "124":
        outcome = "client_timeout"
    else:
        outcome = "died"
    detail = str(oracle.get("detail", "")).replace("\t", " ").replace("\n", " ")[:120]
    print(f"{rep.name}\t{code}\t{int(shipped)}\t{passed}\t{outcome}\t{detail}")
PY
cat "$OUT/summary.tsv"
