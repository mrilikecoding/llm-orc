# A generated test file is run once as a whole before it ships

## The defect

The accept gate runs each generated test in its own process. Tests that share
module-level state pass one by one and fail when the file runs as a whole, and
the file ships. Captured twice live through a real client (2026-11-29): a
workspace module holding `todos = []` with `add_todo`, `complete_todo`, and a
file of three tests that each add to it. One fails under `pytest file`; the
serve replied "Wrote test_todo.py." and the file was red in the workspace. The
second capture was the live run of the drop rule.

Evidence: of 61 accepted recorded tests-only rounds, 2 fail when their file
runs whole under real pytest beside the round's workspace (the two captures)
and 59 pass. The check refuses the harm and no recorded good file.

## What is

`write-tests-round`: ... executor, whole_file (parallel to judge), accept_gate.

- `whole_file_run.py` runs only when the executor passed. It materializes the
  workspace with the executor's own `_materialize`, writes the executor's
  echoed tests (what would ship) as one file at the sandbox root and runs
  `python -B -m pytest -q -rfE --tb=no` there with the executor's child
  environment, bounded by the executor's aggregate budget. It emits
  `whole_file_ran`, `whole_file_pass`, `whole_file_report`.
- Fail closed. The report is failing test names plus the known summary counts,
  identifiers and digits only: no sandbox path or unknown text reaches the wire.
- `accept_gate.py` ANDs it in only when a `whole_file` node is wired; a route
  without it is byte-identical. Reason: `the tests pass one at a time and
  fail when the file runs as a whole: <report>`.
- `tests_envelope.py` puts the whole-file report in the retry note and says the
  tests interfere with each other (the executor report says "all passed").
- A round that dropped tests and then fails whole refuses; no "Left out" line.
- `companion_tests.py` (build route, #123) calls the same `run_whole_file` on
  its standalone file after the per-test run; a failure refuses the companion
  with the same reasons. The build round's own verdict is unchanged.

## Isolation, measured
- The run always uses the sandbox's own empty config (`-c`, a file named so no
  workspace file can be it). A workspace `pytest.ini`, `tox.ini`, `setup.cfg`
  or `pyproject.toml`, or one above the sandbox, cannot change the verdict:
  `addopts = --cov=...` with plugin autoload off is a usage error that would
  refuse every file for that repo. The workspace files are still materialized
  as shown. The repo's own pytest options are not applied in this run; the
  client's run remains the judge. A workspace `conftest.py` is honoured.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`: the verdict depends on pytest alone, not
  on which plugins a host has installed.
- The child environment is the executor's (empty): the serve's own
  `PYTEST_ADDOPTS` and `PYTHONPATH` never reach the run.
- `--basetemp` points inside the sandbox: without it pytest keeps `tmp_path`
  directories in `pytest-of-<user>` in the host's temp dir, which outlives the
  run and names the host user.
- A file holding any `async def test_*` is not run whole
  (`whole_file_skipped: async`) and is not refused for it, so shared state
  beside an async test stays possible (no captured case). Deselecting the
  async tests was tried and removed: `--deselect` matches by node id prefix,
  so `test_a` also drops `test_ab` and can report a partial run as passed.
- Two refusals, both fail closed. `failed` (pytest named failing tests):
  `the tests pass one at a time and fail when the file runs as a whole:
  <report>`, and the retry note says the tests interfere. `not_run` (timeout,
  startup failure such as a `conftest.py` that cannot import, nothing
  collected, no passed test such as an all-skipped file, unreadable output):
  `the tests file could not be run as a whole: <report>`, no interfere advice.
  A wired node that did not run is accepted only for the async skip or a
  failed executor.
- `LLM_ORC_WHOLE_FILE_PYTEST_MODULE`, read from the node's own environment,
  exists for the fail-closed test; generated tests cannot reach it.
- Blind spot: the file runs at the sandbox root, so a real destination under
  `tests/` without a `conftest.py` or `pythonpath` can still fail to import in
  the user's workspace. The per-test run shares it.

## Limits and budget

Pytest measured under a second a file. Worst case per round is now writer
300 s, probe 60 s, executor 60 s, whole_file 45 s, 465 s (420 s before); two
rounds 930 s against 840 s, and 660 s never held for a hung writer. Two rounds
fit 660 s while a writer call stays under 165 s (210 s before); measured calls
are 6 to 14 s. No change.
