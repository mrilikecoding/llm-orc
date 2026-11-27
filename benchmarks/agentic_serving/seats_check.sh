#!/bin/zsh
# Print the seat table of a running serve and fail unless every agentic
# seat is a local one.
#
# Usage: benchmarks/agentic_serving/seats_check.sh [port] > seats.tsv
#
# A baseline row is only comparable with the earlier local rows when every
# `agentic-*` profile resolves to the llama-server provider. An operator
# override that re-seats one tier on a hosted model changes what is being
# measured without changing anything else in the run's output, so the check
# is made on the RUNNING serve (what the turns will use), not on files.
# Record the table with the row.
set -u
PORT=${1:-8765}
U="http://127.0.0.1:$PORT"
health=$(curl -s -m 5 "$U/health") || { echo "no serve on :$PORT" >&2; exit 1; }
echo "# serve $health" >&2
curl -s -m 30 "$U/api/profiles" | python3 -I -c '
import json, sys
data = json.load(sys.stdin)
rows = data if isinstance(data, list) else data.get("profiles", data)
items = rows.items() if isinstance(rows, dict) else [(r.get("name"), r) for r in rows]
seats = sorted((str(n), v) for n, v in items if str(n).startswith("agentic-"))
if not seats:
    sys.exit("no agentic-* profiles listed: is this the serving project?")
bad = []
print("profile\tprovider\tmodel")
for name, prof in seats:
    provider = prof.get("provider") or "llama-server"
    model = prof.get("model")
    print(f"{name}\t{provider}\t{model}")
    if provider != "llama-server":
        bad.append(name)
if bad:
    sys.exit("NOT a local-seats serve; hosted seats: " + ", ".join(bad))
'
