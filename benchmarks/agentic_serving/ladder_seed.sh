#!/bin/zsh
# Make the ladder's fixture repo: a fresh git repo holding the four seed
# files ladder_battery.sh's header specifies, byte for byte.
#
# Usage: benchmarks/agentic_serving/ladder_seed.sh <new-or-empty-dir>
#
# The seed is verified against the hashes every recorded ladder run carries
# in its truth-00.json (for example docs/plans/2026-08-12-arm1-runs/
# small-run3/truth-00.json). A fixture that differs by one byte changes what
# turns 8, 12 and 13 are asked about, so a mismatch refuses to continue. The
# contents below were recovered from recorded transcripts and matched to
# those hashes on 2026-11-27; before that the seed existed only as prose in
# the battery's header.
set -u
DEST=${1:?usage: ladder_seed.sh <new-or-empty-dir>}
DEST=${DEST:A}
mkdir -p "$DEST"
[[ -z "$(ls -A "$DEST" 2>/dev/null)" ]] \
  || { echo "refusing to seed a non-empty directory: $DEST"; exit 1; }

cat > "$DEST/calc.py" <<'PY'
def divide(a, b):
    if b == 0:
        raise ValueError("cannot divide by zero")
    return a / b


def percent(part, whole):
    return divide(part, whole) * 100
PY

cat > "$DEST/metrics.py" <<'PY'
def mean(values):
    if not values:
        raise ValueError("no values")
    return sum(values) / len(values)
PY

cat > "$DEST/buggy.py" <<'PY'
def scale(values, factor):
    return [v * factor for v in values]
PY

cat > "$DEST/test_buggy.py" <<'PY'
import pytest

from buggy import scale


def test_scale_basic():
    assert scale([1, 2], 2) == [2, 4]


def test_scale_empty_raises():
    with pytest.raises(ValueError, match="no values"):
        scale([], 2)
PY

typeset -A WANT
WANT=(
  buggy.py      ad48e6dac4cafb2a3342bc3b1d60910a562317b7c04b4c6888ee5bc83e02b7e9
  calc.py       9b4886a7d55129066d955cc4d606da83bdcea42c883d1c3e4305711f9bedb7a4
  metrics.py    b1c829eadce845cd99f644c1a9c042053d04ac88c3a40e204e75fde59a713050
  test_buggy.py fdf2354a945f96a905d9a321fe537de73777d489d9eceeea28f90620054bf6e9
)
for f in ${(k)WANT}; do
  got="${$(shasum -a 256 "$DEST/$f")%% *}"
  [[ "$got" == "${WANT[$f]}" ]] \
    || { echo "seed mismatch for $f: $got"; exit 1; }
done

git -C "$DEST" init -q
git -C "$DEST" add -A
git -C "$DEST" -c user.name=ladder -c user.email=ladder@example.invalid \
  commit -q -m "seed ladder fixture"
echo "seeded $DEST"
