# Recorded adequate rounds

Test texts the live gate's adequacy check judged adequate, copied verbatim
from the serve records under `/Users/Shared/llm-orc-runs/`
(`<run>/<serve>/state/artifacts/serving/<record>/execution.json`, the
`executor` node of the named round). One per recorded turn, plus the
`pytest.raises` and `subprocess` shapes; no recorded adequate round uses
unittest. Pinned adequate by
`test_recorded_adequate_rounds_stay_adequate` in
`tests/unit/serving/test_adequacy_check.py`.

- `add-todo-mutation.txt`: `2026-11-28-main-records-ladder/serve-1`, record `20261128-202810-886`, round 1, turn "write a function that adds a todo item to a list in todo.py".
- `complete-todo-subscript.txt`: `2026-11-28-main-records-ladder/serve-1`, record `20261128-202949-176`, round 1, turn "add a complete_todo function to todo.py that marks a todo done".
- `tests-for-todo.txt`: `2026-11-28-main-records-ladder/serve-1`, record `20261128-203025-140`, round 1, turn "write tests for todo.py".
- `storage-create.txt`: `2026-11-28-main-records-ladder/serve-1`, record `20261128-203512-513`, round 1, turn "create storage.py with save_todos and load_todos functions using json".
- `persist-with-storage.txt`: `2026-11-28-main-records-ladder/serve-1`, record `20261128-204052-079`, round 1, turn "update todo.py to persist todos using storage.py".
- `calc-direct-and-try.txt`: `2026-11-28-main-records-ladder/serve-1`, record `20261128-204122-933`, round 1, turn "write tests for existing calc.py".
- `calc-pytest-raises.txt`: `2026-11-28-main-records-ladder/serve-3`, record `20261128-211540-572`, round 2, turn "write tests for existing calc.py".
- `metrics-direct.txt`: `2026-11-28-main-records-ladder/serve-1`, record `20261128-204218-852`, round 1, turn "write tests for the metrics module".
- `add-two-numbers.txt`: `2026-11-28-main-records-ladder/serve-probe`, record `20261128-213830-574`, round 1, turn "Write a function that adds two numbers in add.py.".
- `store-remove-tmp-path.txt`: `2026-11-28-main-records-ladder/serve-probe`, record `20261128-212015-591`, round 1, turn "In todo/storage.py, add a remove(todo_id) method to TodoStore ...".
- `store-remove-method.txt`: `2026-11-28-main-records-ladder/serve-probe`, record `20261128-212502-917`, round 1, turn "Add a remove(todo_id) method to the TodoStore class in todo/storage.py ...".
- `cli-done-command.txt`: `2026-11-28-main-records-ladder/serve-probe`, record `20261128-212903-481`, round 1, turn "Add a 'done' command to the CLI in todo/cli.py ...".
- `priority-support.txt`: `2026-11-28-main-records-ladder/serve-probe`, record `20261128-213650-361`, round 1, turn "Add priority support to the todo app ...".
- `subprocess-cli.txt`: `2026-11-29-edit-gate-live-2/serve-probe`, record `20261129-004947-551`, round 1, turn "Add priority support to the todo app ..." (asserts on `subprocess.run` output).
