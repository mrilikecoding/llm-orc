# Tests-only rounds drop the generated tests that fail

## Rule

For a tests-only ask the existing code is the ground truth. A round drops the generated tests that fail against it,
ships the survivors if they still pass and are adequate, and the reply says
which tests were left out and how many.

## Evidence

Replay of every recorded tests-only turn (63 turns, 2026-11-28 and 2026-11-29):
10 were refused, all for "tests did not pass". In all 10 the survivors pass
together and the adequacy check accepts them. The dropped tests were invented validation (`percent(-10, 5)` expected to
raise), exact float equality (`mean([0.1, 0.2, 0.3]) == 0.2`) and wrong
exception types. One refused round had 0 of 12 passing (`NameError` in every
test) and still refuses.

## Shape

`write-tests-round`: test_writer, gather, probe, prune, executor, judge, accept_gate, envelope.

- `probe` and `executor` are both `accept_executor.py`. `prune`
  (`tests_prune.py`) reads probe's verdict and gather's contract and emits the
  contract for the real run plus `dropped_tests`. What ships is still what
  ran, against unchanged code. `judge` and `accept_gate` are untouched and
  judge the survivors; none left, or inadequate ones, refuse.
- `accept_executor.py` reports `failed_tests` (isolated tests whose own run
  failed) and `failures_unattributed`, each only when present. `failed_tests`
  now appears on any failing run, the build route included; only the prune
  reads it. The prune never reads the report text.
- A dropped function goes with its decorators, the column-0 comment lines
  directly above it and the blank lines above those; everything else stays
  byte for byte.
- `tests_envelope.py` puts `tests_dropped` in diagnostics when non-empty.

No-drop conditions (the gather contract passes through, the real run refuses
as before): the probe ran tests and at least one failed and one survives; every
failure is a named top-level `def test_*` (no class case, load failure,
timeout, spent budget or isolation cap); no failure is an unprovided fixture;
the source parses; no dropped name is mentioned outside its own def (a
`__main__` guard would raise NameError, and the sandbox never runs it).

Limits: a unittest.TestCase method is a nested `test_*` def, so the executor
names nothing and such a suite is never pruned. Past the 20-test isolation
cap nothing is dropped. A test that fails for an environment reason (a missing
package, a file never shown) is dropped and named the same way. There is no
floor: one adequate survivor ships, with the count stated. The multi-file
`writes` preamble and the unfinished/budget paths have no unit pins (the real
run is the backstop).
The comment cut takes any column-0 comment block directly above a dropped
test, a file header or pragma line included; references to a dropped name
written as strings (`__all__`, `globals()[...]`) are not seen (second review).

## The reply

The ack after a confirmed write is composed from history alone and cannot know
what the file left out. The statement holds whether or not the client applies
the write, so it rides in the same assistant message as the call:
`Left out 2 generated tests that did not pass when run against the existing
code: test_a, test_b.` Names appear only when all are plain
identifiers, else the count stands alone. The ack and a turn that dropped
nothing are unchanged. An older caller ignores `preamble` and ships the write
without the sentence.

Path: envelope `diagnostics.tests_dropped`, `shape`, `form_gate`, `emit`
(composes `preamble`), `_outcome_chunks` (a `ContentDelta` before the
`ClientToolCall`, never before a refusal). The non-streaming body in
`v1_chat_completions.py` used to null all content on tool-call messages.

History readers (ack, write detection, `_task_from`, reject kinds, the recall
ledger) ignore the text. `_render_context` shows a confirmed write as
`[wrote <path>]`; an unconfirmed one renders `assistant: Left out ...` (pinned).

## Round time and repairs

Worst case per round: writer timeout 300 s, probe 60 s, executor 60 s (45 s
budget plus one 15 s child), 420 s against 360 s before. Two rounds are 840 s
against 720 s; 660 s never held for a hung writer. At the measured 6 to 14 s
per writer call two rounds take about 270 s, and fit 660 s while a call stays
under 210 s (270 s before). No change.

Repairs run twice on a pruned round; they are no-ops on repaired text and the
shipped file equals one pass over the survivors (pinned).
