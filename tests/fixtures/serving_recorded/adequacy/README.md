# Recorded adequacy cases

Test texts the gated round's executor echoed and the adequacy check judged,
copied verbatim from the serve records under `/Users/Shared/llm-orc-runs/`
(`<run>/<serve>/state/artifacts/serving/<record>/execution.json`, the
`executor` and `judge` nodes of the named round). Pinned by
`tests/unit/serving/test_adequacy_check.py`.

- `storage-name-and-readback.txt`: `2026-11-29-edit-gate-live-4/serve-1`,
  record `20261129-024533-790`, round 1, turn "create storage.py with
  save_todos and load_todos functions using json". Was inadequate; is
  adequate (`loaded = load_todos(path)` then `assert loaded == [...]`, and a
  file read back with `json.load` compared with a literal).
- `storage-candidate.txt`: the code candidate of that same round (its tests
  passed); the chain test runs it with the tests above.
- `storage-read-text.txt`: `2026-11-29-edit-gate-live-3/serve-3`, record
  `20261129-014944-005`, round 1, same turn. Was inadequate; is adequate
  (`data = f.read()` after the save, compared with a JSON string literal).
- `storage-tempfile-readback.txt`: `2026-11-29-edit-gate-live-4/serve-1`,
  record `20261129-024533-790`, round 2, same turn. Was inadequate; is
  adequate (`data = json.load(tmpfile)` inside a `with`, compared with a
  literal).
- `priority-subscript-of-name.txt`: `2026-11-29-edit-gate-live-4/serve-probe`,
  record `20261129-033615-712`, round 1, turn "Add priority support to the
  todo app". Was inadequate; is adequate (`todo = store.add(...)` then
  `assert todo["priority"] == "high"`).
- `ruff-probe-subprocess-result.txt`: `2026-11-29-edit-gate-live-3/serve-probe`,
  record `20261129-020800-442`, round 1, turn "Run ruff check on the project
  and report what it finds." Was inadequate; is adequate under the rule
  (`result = subprocess.run([...])` then `assert result.returncode == 0`),
  the verdict the check already gives the direct form
  `assert subprocess.run([...]).returncode == 0`. The check does not know
  which call is the code under test. The round's tests failed, so it was
  refused on that term regardless.
- `ruff-probe-handler-only.txt`: same record, round 2. Was inadequate; stays
  inadequate (the only assert is `assert False` in an `except` handler).
