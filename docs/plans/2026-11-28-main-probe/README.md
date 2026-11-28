# The probe and T1 on main with the keep-alive and the gate fixture (2026-11-28)

Main at `7fdb76b1` (`commit.txt`, clean tree), every agentic seat local
(`seats.tsv`), OpenCode 1.18.31, one serve start per gate. On main at
this commit: the 14B test-writer, `node-times.jsonl`, the stream
keep-alive, the gate's `tmp_path`. Not on main: code and tests in one
turn (#123). Other work was running on the rig during the probe, so its
wall times are high.

## T1: 5 correct of 5 (`t1/`)

77 to 96 s a turn. With the two runs of 2026-11-27 that is 15 of 15 on
the 14B test-writer over three runs.

## The probe: 2 of 7 (`probe/`), judged from the truth files

| Turn | Result | Wall | Note |
|---|---|---|---|
| 1 `remove()` + tests | refused at the tests seat | 52 s | unchanged; #123 is not on main |
| 2 `remove()` alone | correct: the whole post-edit file, existing tests pass | 128 s | |
| 3 CLI `done` + new test file | refused at the tests seat | 59 s | unchanged |
| 4 run the tests | `3 passed`, matches the client | 3 s | |
| 5 run ruff | prose, nothing run | 12 s | unchanged |
| 6 priority across three files | honest gate rejection after two rounds | 480 s | one request, no abort; on 2026-11-27 it was restarted every 300 s until the 780 s cap |
| 7 control `add.py` | **refused** after two rounds | 286 s | correct in the three runs before this one |

Turn 6 is the keep-alive's live row: a turn ran for eight minutes on one
request and ended with the serve's own answer.

## The two rejected builds (the serve's execution artifacts, not copied)

- **Turn 7.** For "a function that adds two numbers" the test-writer
  wrote eleven tests, among them `add("10", "20") == 30` and
  `add("a", 5)` raising `TypeError`: requirements the ask does not
  state. Round 1 ended in unreadable runner output; round 2 held those
  tests and the code failed `add("a", 5)` with a `ValueError`.
- **Turn 6.** The code failed to load in both rounds (`SyntaxError` at
  line 39, then line 31). The code that came back also replaced the
  existing `TodoStore` (new id scheme, no JSON list shape), and the ask
  spans three files, which one build cannot deliver.

## Where the time goes (`probe/node-times.jsonl`)

| Turn | Round | Test-writer | Coder | Critic | Synthesizer |
|---|---|---|---|---|---|
| 2 | 1 | 22.5 s | 55.2 s | 13.1 s | 34.5 s |
| 6 | 1 | 33.9 s | 106.7 s | 16.6 s | 57.6 s |
| 6 | 2 | 38.5 s | 139.0 s | 20.5 s | 60.6 s |
| 7 | 1 | 22.6 s | 55.2 s | 9.7 s | 20.6 s |
| 7 | 2 | 26.4 s | 103.0 s | 13.9 s | 29.6 s |

The code-writer's three model calls are 80 to 85 percent of a round.
