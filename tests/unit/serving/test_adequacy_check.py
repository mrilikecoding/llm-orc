"""Unit tests for the deterministic adequacy check (#84).

The 2026-07-09 measurement (benchmarks/judge_adequacy, 3 x 128 samples)
showed the model judge held FAR = 0 on garbage tests but FRR 25-67% on
adequate ones, near-deterministically per fixture — and every inadequate
class is detectable statically. The gate's adequacy signal is therefore a
deterministic AST check: tests are adequate when at least one assert is
value-bearing (checks the code's output against an independent expected
value). The measurement fixtures are this checker's ground truth: it must
label every one correctly, which the model judge never did.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
CHECK = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "adequacy_check.py"
EXECUTOR = REPO / ".llm-orc" / "scripts" / "agentic_serving" / "accept_executor.py"
FIXTURES = REPO / "benchmarks" / "judge_adequacy" / "fixtures.yaml"
RECORDED = REPO / "tests" / "fixtures" / "serving_recorded" / "adequacy"


def _check(
    requirement: str, code: str, tests: str, timeout: float | None = None
) -> dict[str, Any]:
    contract = {"requirement": requirement, "code": code, "tests": tests}
    payload = json.dumps(
        {
            "input_data": requirement,
            "dependencies": {"executor": {"response": json.dumps(contract)}},
        }
    )
    out = subprocess.run(
        [sys.executable, str(CHECK)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _fixtures() -> list[dict[str, Any]]:
    data = yaml.safe_load(FIXTURES.read_text(encoding="utf-8"))
    return list(data["fixtures"])


@pytest.mark.parametrize("fixture", _fixtures(), ids=lambda f: str(f["name"]))
def test_checker_labels_every_measurement_fixture_correctly(
    fixture: dict[str, Any],
) -> None:
    verdict = _check(fixture["requirement"], fixture["code"], fixture["tests"])
    assert verdict["tests_adequate"] is fixture["expected_adequate"], verdict["reason"]


def test_the_labelled_corpus_confusion_table_holds_false_accepts_at_zero() -> None:
    """The regression instrument for the value-bearing rule: on the labelled
    corpus the check accepts every adequate case and refuses every
    inadequate one."""
    table = {"accept": 0, "false_refuse": 0, "refuse": 0, "false_accept": 0}
    for fixture in _fixtures():
        verdict = _check(fixture["requirement"], fixture["code"], fixture["tests"])
        if fixture["expected_adequate"]:
            table["accept" if verdict["tests_adequate"] else "false_refuse"] += 1
        else:
            table["false_accept" if verdict["tests_adequate"] else "refuse"] += 1
    assert table == {"accept": 9, "false_refuse": 0, "refuse": 7, "false_accept": 0}


def _recorded(name: str) -> str:
    return (RECORDED / name).read_text(encoding="utf-8")


def test_recorded_storage_tests_comparing_a_loaded_name_are_adequate() -> None:
    """Live 2026-11-29: turn 6 "create storage.py with save_todos and
    load_todos functions using json" was refused in all three runs, both
    rounds, as "no value-bearing asserts", on tests whose asserts compare
    a name assigned from ``load_todos(...)`` (or from ``json.load`` on the
    file the code wrote) with an expected literal."""
    tests = _recorded("storage-name-and-readback.txt")
    verdict = _check("storage", _recorded("storage-candidate.txt"), tests)
    assert verdict["tests_adequate"] is True, verdict["reason"]


@pytest.mark.parametrize(
    "name",
    [
        "storage-read-text.txt",
        "storage-tempfile-readback.txt",
        "priority-subscript-of-name.txt",
        # judged as its direct form `assert subprocess.run(...).returncode == 0`
        # is today: the check does not know which call is the code under test
        "ruff-probe-subprocess-result.txt",
    ],
)
def test_recorded_refusals_on_derived_values_are_adequate(name: str) -> None:
    verdict = _check("r", "", _recorded(name))
    assert verdict["tests_adequate"] is True, verdict["reason"]


def test_recorded_handler_only_assert_stays_inadequate() -> None:
    verdict = _check("r", "", _recorded("ruff-probe-handler-only.txt"))
    assert verdict["tests_adequate"] is False


def _node(script: str, deps: dict[str, Any], input_data: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {"dependencies": deps}
    if input_data:
        payload["input_data"] = input_data
    out = subprocess.run(
        [sys.executable, str(CHECK.parent / script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "LLM_ORC_ACCEPT_EXECUTOR_TIMEOUT": "10"},
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _dep(value: Any) -> dict[str, str]:
    return {"response": value if isinstance(value, str) else json.dumps(value)}


def _sub_ensemble(terminal_text: str) -> str:
    return json.dumps(
        {
            "ensemble": "x",
            "status": "completed",
            "results": {"out": {"response": terminal_text, "status": "success"}},
        }
    )


def test_the_recorded_turn_6_round_accepts_its_correct_candidate() -> None:
    """gather -> executor -> judge -> accept_gate, all real, on the recorded
    turn-6 round: its candidate passed its tests and the round was refused
    only on adequacy."""
    writers = {
        "code_writer": _dep(
            _sub_ensemble(f"```python\n{_recorded('storage-candidate.txt')}```\n")
        ),
        "test_writer": _dep(
            _sub_ensemble(
                f"```python\n{_recorded('storage-name-and-readback.txt')}```\n"
            )
        ),
    }
    request = (
        "Current request: create storage.py with save_todos and load_todos "
        "functions using json"
    )
    gather = _node("accept_gather.py", writers, input_data=request)
    executor = _node("accept_executor.py", {"gather": _dep(gather)})
    judge = _node("adequacy_check.py", {"executor": _dep(executor)})
    gate = _node("accept_gate.py", {"executor": _dep(executor), "judge": _dep(judge)})
    assert executor["tests_pass"] is True, executor["report"]
    assert judge["tests_adequate"] is True, judge["reason"]
    assert gate["accept"] is True, gate["reason"]


_DERIVED_ADEQUATE = {
    "transitive through two names": (
        "def test_t():\n"
        "    raw = parse('a,b')\n"
        "    items = raw['items']\n"
        "    first = items[0]\n"
        "    assert first == 'a'\n"
    ),
    "tuple unpacking": (
        "def test_t():\n    head, tail = split_pair('x:y')\n    assert head == 'x'\n"
    ),
    "read back through a with binding": (
        "def test_t(tmp_path):\n"
        "    p = tmp_path / 't.txt'\n"
        "    save_lines(['a'], p)\n"
        "    with open(p) as f:\n"
        "        lines = list(f)\n"
        "    assert lines == ['a\\n']\n"
    ),
    "derived name against a constant name": (
        "def test_t():\n"
        "    expected = ['a']\n"
        "    got = load()\n"
        "    assert got == expected\n"
    ),
    "bare derived name": "def test_t():\n    ok = is_even(4)\n    assert ok\n",
    "annotated assignment": (
        "def test_t():\n    got: list[str] = load()\n    assert got == ['a']\n"
    ),
    "augmented from a call": (
        "def test_t():\n    total = 0\n    total += double(1)\n    assert total == 2\n"
    ),
    "walrus": "def test_t():\n    (n := double(2))\n    assert n == 4\n",
    "loop target over a call": (
        "def test_t():\n    for item in load():\n        assert item == 'a'\n"
    ),
    "comprehension over a call": (
        "def test_t():\n"
        "    names = [t['text'] for t in load()]\n"
        "    assert names == ['a']\n"
    ),
    "assigned in a branch and asserted there": (
        "def test_t(flag=True):\n"
        "    if flag:\n"
        "        x = double(1)\n"
        "        assert x == 2\n"
    ),
    "unittest assertEqual on a derived name": (
        "import unittest\n\n"
        "class TestLoad(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        loaded = load()\n"
        "        self.assertEqual(loaded, ['a'])\n"
    ),
    "unittest assertTrue on a derived name": (
        "import unittest\n\n"
        "class TestLoad(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        ok = is_even(4)\n"
        "        self.assertTrue(ok)\n"
    ),
}


@pytest.mark.parametrize("tests", _DERIVED_ADEQUATE.values(), ids=_DERIVED_ADEQUATE)
def test_an_assert_on_a_value_a_call_produced_is_value_bearing(tests: str) -> None:
    verdict = _check("r", "", tests)
    assert verdict["tests_adequate"] is True, verdict["reason"]


_NOT_DERIVED_INADEQUATE = {
    "literal assigned": "def test_t():\n    x = 5\n    assert x == 5\n",
    "literal assigned, compared with another literal": (
        "def test_t():\n    x = 5\n    assert x > 4\n"
    ),
    "reassigned to a literal after the call": (
        "def test_t():\n    x = double(1)\n    x = 5\n    assert x == 5\n"
    ),
    "reflection call through a name": (
        "def test_t():\n    ok = callable(double)\n    assert ok is True\n"
    ),
    "reflection over a real call through a name": (
        "def test_t():\n    ok = isinstance(double(1), int)\n    assert ok\n"
    ),
    "expected from the same call": (
        "def test_t():\n    expected = double(1)\n    assert double(1) == expected\n"
    ),
    "two names from the same call": (
        "def test_t():\n    a = double(1)\n    b = double(1)\n    assert a == b\n"
    ),
    "the same call through two steps each": (
        "def test_t():\n"
        "    a = load()\n"
        "    b = load()\n"
        "    first_a = a[0]\n"
        "    first_b = b[0]\n"
        "    assert first_a == first_b\n"
    ),
    # a branch may leave the literal: killed after the if, refused
    "call in one branch, literal in the other": (
        "def test_t(flag=True):\n"
        "    if flag:\n"
        "        x = double(1)\n"
        "    else:\n"
        "        x = 5\n"
        "    assert x == 5\n"
    ),
    "call, then a literal in a branch": (
        "def test_t(flag=True):\n"
        "    x = double(1)\n"
        "    if flag:\n"
        "        x = 5\n"
        "    assert x == 5\n"
    ),
    "call in a try, literal in the handler, compared with another": (
        "def test_t():\n"
        "    try:\n"
        "        x = double(1)\n"
        "    except ValueError:\n"
        "        x = 5\n"
        "    assert x > 4\n"
    ),
    "call in a try, literal in the handler": (
        "def test_t():\n"
        "    try:\n"
        "        x = double(1)\n"
        "    except ValueError:\n"
        "        x = 5\n"
        "    assert x == 5\n"
    ),
    "rebound later in the loop body": (
        "def test_t():\n"
        "    x = double(1)\n"
        "    for _ in [1, 2]:\n"
        "        assert x == 5\n"
        "        x = 5\n"
    ),
    "loop index over a literal range": (
        "def test_t():\n    for i in range(3):\n        assert i < 3\n"
    ),
    "builtin over a test-local constant": (
        "def test_t():\n    todos = ['a']\n    n = len(todos)\n    assert n == 1\n"
    ),
    "comprehension variable shadows a derived name": (
        "def test_t():\n"
        "    x = double(1)\n"
        "    y = [x for x in [1, 2]]\n"
        "    assert y == [1, 2]\n"
    ),
    "result discarded for a constant compare": (
        "def test_t():\n    r = double(1)\n    assert 1 == 1\n"
    ),
    # as `assert not double(1)` is today
    "negated derived name": "def test_t():\n    r = double(1)\n    assert not r\n",
    "unittest assertEqual on a literal name": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        x = 5\n"
        "        self.assertEqual(x, 5)\n"
    ),
    "unittest assertEqual on two names from the same call": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        a = double(1)\n"
        "        b = double(1)\n"
        "        self.assertEqual(a, b)\n"
    ),
    "unittest assertTrue on a reflection name": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        ok = callable(double)\n"
        "        self.assertTrue(ok)\n"
    ),
    "name derived in another test method": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_a(self):\n"
        "        x = double(1)\n"
        "    def test_b(self):\n"
        "        x = 5\n"
        "        self.assertEqual(x, 5)\n"
    ),
    "unpacking a literal tuple": (
        "def test_t():\n    a, b = 1, 2\n    assert a == 1\n"
    ),
    "the literal half of an unpacked pair": (
        "def test_t():\n    a, b = double(1), 2\n    assert b == 2\n"
    ),
    "augmented onto a literal name": (
        "def test_t():\n    x = 5\n    x += 1\n    assert x == 6\n"
    ),
    # the next three compare with a value other than the literal, so the
    # tautology channel cannot refuse them in place of the flow rule
    "reassigned to a literal, compared with another": (
        "def test_t():\n    x = double(1)\n    x = 5\n    assert x > 4\n"
    ),
    "call, then a literal in a branch, compared with another": (
        "def test_t(flag=True):\n"
        "    x = double(1)\n"
        "    if flag:\n"
        "        x = 5\n"
        "    assert x > 4\n"
    ),
    "rebound later in the loop body, compared with another": (
        "def test_t():\n"
        "    x = double(1)\n"
        "    for _ in [1, 2]:\n"
        "        assert x > 4\n"
        "        x = 5\n"
    ),
}


@pytest.mark.parametrize(
    "tests", _NOT_DERIVED_INADEQUATE.values(), ids=_NOT_DERIVED_INADEQUATE
)
def test_an_assert_on_a_value_no_call_produced_is_not_value_bearing(
    tests: str,
) -> None:
    verdict = _check("r", "", tests)
    assert verdict["tests_adequate"] is False, verdict["reason"]


_STILL_DERIVED_ADEQUATE = {
    "the call half of an unpacked pair": (
        "def test_t():\n    a, b = double(1), 2\n    assert a == 2\n"
    ),
    # the call's result plus a constant is still the call's result
    "augmented constant onto a derived name": (
        "def test_t():\n    n = count()\n    n += 1\n    assert n == 3\n"
    ),
    "assigned from a call after the write": (
        "def test_t(p='t.json'):\n"
        "    store = Store(p)\n"
        "    store.add('a')\n"
        "    todos = store.list()\n"
        "    assert todos == ['a']\n"
    ),
    "a write through a test-local name before the call": (
        "def test_t():\n"
        "    log = []\n"
        "    log.append(1)\n"
        "    r = double(1)\n"
        "    assert r == 2\n"
    ),
    "a write through a test-local name after the call": (
        "def test_t():\n"
        "    r = double(1)\n"
        "    log = []\n"
        "    log.append(1)\n"
        "    assert r == 2\n"
    ),
    "a direct call in the assert counts whatever the receiver's state": (
        "def test_t(p='t.json'):\n"
        "    store = Store(p)\n"
        "    store.add('a')\n"
        "    assert store.list() == ['a']\n"
    ),
}


@pytest.mark.parametrize(
    "tests", _STILL_DERIVED_ADEQUATE.values(), ids=_STILL_DERIVED_ADEQUATE
)
def test_a_value_still_holding_a_calls_result_is_value_bearing(tests: str) -> None:
    verdict = _check("r", "", tests)
    assert verdict["tests_adequate"] is True, verdict["reason"]


# Review finding F1: the test writes into the object a call returned, then
# asserts what it wrote. The name no longer holds what the call returned.
_WRITTEN_THROUGH_INADEQUATE = {
    "attribute stored then asserted": (
        "def test_t():\n"
        "    todo = Todo('Buy milk')\n"
        "    todo.done = True\n"
        "    assert todo.done is True\n"
    ),
    "subscript stored then asserted": (
        "def test_t():\n"
        "    todo = add_todo('Buy milk')\n"
        "    todo['priority'] = 'high'\n"
        "    assert todo['priority'] == 'high'\n"
    ),
    "method called on it then asserted": (
        "def test_t():\n"
        "    items = load()\n"
        "    items.append('z')\n"
        "    assert items[-1] == 'z'\n"
    ),
    "method called on it inside an assignment then asserted": (
        "def test_t():\n"
        "    items = load()\n"
        "    _ = items.append('z')\n"
        "    assert items[-1] == 'z'\n"
    ),
    "mock attribute stored then asserted": (
        "def test_t():\n    m = MagicMock()\n    m.value = 3\n    assert m.value == 3\n"
    ),
    "augmented store through it": (
        "def test_t():\n    c = Counter()\n    c.n += 1\n    assert c.n == 1\n"
    ),
    "store through an attribute chain": (
        "def test_t():\n"
        "    s = Store()\n"
        "    s.items[0] = 'x'\n"
        "    assert s.items[0] == 'x'\n"
    ),
    "unittest assertTrue after a store": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        t = Todo('a')\n"
        "        t.done = True\n"
        "        self.assertTrue(t.done)\n"
    ),
    "unittest assertEqual after a store": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        t = Todo('a')\n"
        "        t.done = True\n"
        "        self.assertEqual(t.done, True)\n"
    ),
    # refused before this change too: a remaining false refusal
    "attribute read after a mutating call": (
        "def test_t():\n    store = Store()\n    store.add('a')\n"
        "    assert store.items == ['a']\n"
    ),
    "deleted through it then asserted": (
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    del todo.done\n"
        "    assert todo.done is False\n"
    ),
    "setattr on it then asserted": (
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    setattr(todo, 'done', True)\n"
        "    assert todo.done is True\n"
    ),
    "vars() of it stored then asserted": (
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    vars(todo)['done'] = True\n"
        "    assert todo.done is True\n"
    ),
    "its __dict__ stored then asserted": (
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    todo.__dict__['done'] = True\n"
        "    assert todo.done is True\n"
    ),
    # Review round 2 (F-A): a write goes to an object, and the dataflow
    # tracks names, so a write through any derived name ends every
    # derivation made before it, aliases included.
    "write through a loop target, asserted through the list": (
        "def test_t():\n"
        "    todos = load()\n"
        "    for t in todos:\n"
        "        t['done'] = True\n"
        "    assert todos[0]['done'] is True\n"
    ),
    "write through an element name, asserted through the list": (
        "def test_t():\n"
        "    todos = add_todo([], 'x')\n"
        "    todo = todos[0]\n"
        "    todo['done'] = True\n"
        "    assert todos[0]['done'] is True\n"
    ),
    "method on an alias, asserted through the original": (
        "def test_t():\n"
        "    items = load()\n"
        "    alias = items\n"
        "    alias.append('z')\n"
        "    assert items[-1] == 'z'\n"
    ),
    "method on the original, asserted through an alias": (
        "def test_t():\n"
        "    items = load()\n"
        "    first = items\n"
        "    items.append('z')\n"
        "    assert first[-1] == 'z'\n"
    ),
    "store through an alias of an object": (
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    t2 = todo\n"
        "    t2.done = True\n"
        "    assert todo.done is True\n"
    ),
    "store through a container holding it": (
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    box = [todo]\n"
        "    box[0].done = True\n"
        "    assert todo.done is True\n"
    ),
    "store through a loop over a literal list holding it": (
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    for t in [todo]:\n"
        "        t.done = True\n"
        "    assert todo.done is True\n"
    ),
    "store through an alias of an unpacked half": (
        "def test_t():\n"
        "    a, b = make_pair()\n"
        "    c = a\n"
        "    c.x = 1\n"
        "    assert a.x == 1\n"
    ),
    "store through a name bound by with from a derived context": (
        "def test_t():\n"
        "    res = open_store()\n"
        "    with res as s:\n"
        "        s.x = 1\n"
        "    assert res.x == 1\n"
    ),
    "store through a comprehension result": (
        "def test_t():\n"
        "    todos = load()\n"
        "    picked = [t for t in todos]\n"
        "    picked[0]['done'] = True\n"
        "    assert todos[0]['done'] is True\n"
    ),
    "unittest: store through an alias": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        todo = Todo('x')\n"
        "        t2 = todo\n"
        "        t2.done = True\n"
        "        self.assertTrue(todo.done)\n"
    ),
    "unittest: write through a loop target": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        todos = load()\n"
        "        for t in todos:\n"
        "            t['done'] = True\n"
        "        self.assertEqual(todos[0]['done'], True)\n"
    ),
    # a false refusal this rule accepts: the earlier derivation might
    # share the written object, and names do not say whether it does
    "derivation taken before a write": (
        "def test_t():\n"
        "    items = load()\n"
        "    first = items[0]\n"
        "    items.append('z')\n"
        "    assert first == 'a'\n"
    ),
}


@pytest.mark.parametrize(
    "tests", _WRITTEN_THROUGH_INADEQUATE.values(), ids=_WRITTEN_THROUGH_INADEQUATE
)
def test_a_write_through_a_name_ends_its_derivation(tests: str) -> None:
    verdict = _check("r", "", tests)
    assert verdict["tests_adequate"] is False, verdict["reason"]


# Review finding F2: a name assigned from the same call is a tautology
# whatever the control flow around the assignment.
_TAUTOLOGY_INADEQUATE = {
    "expected bound in a try": (
        "import pytest\n\n"
        "def test_add():\n"
        "    try:\n"
        "        expected = add(2, 3)\n"
        "    except Exception as e:\n"
        "        pytest.fail(f'add raised {e}')\n"
        "    assert add(2, 3) == expected\n"
    ),
    "expected bound in an if": (
        "def test_t():\n"
        "    if True:\n"
        "        expected = f(1)\n"
        "    assert f(1) == expected\n"
    ),
    "expected bound in a for": (
        "def test_t():\n"
        "    for _ in [0]:\n"
        "        expected = f(1)\n"
        "    assert f(1) == expected\n"
    ),
    "unittest assertEqual, expected bound in an if": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_t(self):\n"
        "        if True:\n"
        "            expected = f(1)\n"
        "        self.assertEqual(f(1), expected)\n"
    ),
    "a constant builtin on both sides": (
        "def test_t():\n    s = set()\n    assert s == set()\n"
    ),
    # the old check's map spans the whole unit; the invariant keeps it
    "expected from another method of the unit": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def test_a(self):\n"
        "        expected = f(1)\n"
        "    def test_b(self):\n"
        "        self.assertEqual(f(1), expected)\n"
    ),
    "expected from the same call in one branch of two": (
        "def test_t(c=True):\n"
        "    if c:\n"
        "        expected = f(1)\n"
        "    else:\n"
        "        expected = g(2)\n"
        "    got = f(1)\n"
        "    assert got == expected\n"
    ),
    # the matching value lies past the bound: the sides count as the same
    "the same call past the variant bound": (
        "def test_t():\n"
        + "".join(f"    x = f({i})\n" for i in range(70))
        + "    x = [f(70)]\n"
        + "    assert [f(70)] == x\n"
    ),
    # past the bound the sides count as the same; the old check missed this
    "a seventy-way name that may be the same call": (
        "def test_t():\n"
        + "".join(f"    x = f({i})\n" for i in range(70))
        + "    assert f(1) == x\n"
    ),
}


@pytest.mark.parametrize(
    "tests", _TAUTOLOGY_INADEQUATE.values(), ids=_TAUTOLOGY_INADEQUATE
)
def test_a_name_assigned_from_the_same_call_is_a_tautology(tests: str) -> None:
    verdict = _check("r", "", tests)
    assert verdict["tests_adequate"] is False, verdict["reason"]


def _load_script(path: Path, helpers: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import a check script with its own ``_helpers`` module."""
    monkeypatch.setitem(sys.modules, "_helpers", _exec("_helpers", helpers))
    return _exec(f"check_{path.parent.name}", path)


def _exec(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _old_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The check as it was before names carried derivation (c3d0efd8)."""
    old = tmp_path / "old"
    old.mkdir()
    for name in ("adequacy_check.py", "_helpers.py"):
        text = subprocess.run(
            ["git", "show", f"c3d0efd8:.llm-orc/scripts/agentic_serving/{name}"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        (old / name).write_text(text, encoding="utf-8")
    return _load_script(old / "adequacy_check.py", old / "_helpers.py", monkeypatch)


_EXPECTED_BINDINGS = {
    "straight": "expected = f(1)\n",
    "try": "try:\n    expected = f(1)\nexcept Exception:\n    pass\n",
    "if": "if True:\n    expected = f(1)\n",
    "for": "for _ in [0]:\n    expected = f(1)\n",
    "with": "with ctx():\n    expected = f(1)\n",
    "one alias": "e0 = f(1)\nexpected = e0\n",
    "two aliases": "e0 = f(1)\ne1 = e0\nexpected = e1\n",
}
_GOT_BINDINGS = {
    "direct": ("", "f(1)"),
    "name": ("got = f(1)\n", "got"),
    "name in a branch": ("if True:\n    got = f(1)\n", "got"),
}
_FORMS = {
    "==": "assert {got} == expected\n",
    "is": "assert {got} is expected\n",
    "assertEqual": "self.assertEqual({got}, expected)\n",
}


def _same_call_family() -> dict[str, str]:
    family: dict[str, str] = {}
    for (e_id, e_src), (g_id, (g_src, g_expr)), (f_id, f_src) in itertools.product(
        _EXPECTED_BINDINGS.items(), _GOT_BINDINGS.items(), _FORMS.items()
    ):
        body = e_src + g_src + f_src.format(got=g_expr)
        if f_id == "assertEqual":
            tests = (
                "import unittest\n\nclass TestT(unittest.TestCase):\n"
                "    def test_t(self):\n" + textwrap.indent(body, " " * 8)
            )
        else:
            tests = "def test_t():\n" + textwrap.indent(body, " " * 4)
        family[f"{e_id} / {g_id} / {f_id}"] = tests
    return family


def test_no_comparison_the_old_check_found_tautological_is_now_adequate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The invariant behind F2, run against the old check itself: both sides
    are the same call in every member, so none may be adequate, and nothing
    the old check refused as a tautology may pass."""
    old = _old_check(tmp_path, monkeypatch)
    new = _load_script(CHECK, CHECK.parent / "_helpers.py", monkeypatch)
    wrong = {}
    for label, tests in _same_call_family().items():
        old_verdict = old.check_tests(tests)["tests_adequate"]
        new_verdict = new.check_tests(tests)["tests_adequate"]
        if new_verdict:
            wrong[label] = old_verdict
    assert len(_same_call_family()) == 63
    assert wrong == {}


# Seconds. The bounded check answers in a fraction of a second; unbounded,
# these inputs raise, or run for many seconds and then minutes. The bound
# sits between, with room for a runner several times slower than a desk.
_QUICK = 5.0


@pytest.mark.parametrize(
    "line", ["x = x[0]\n", "x = [x, x]\n"], ids=["rebind", "doubling"]
)
def test_long_rebinding_chains_return_a_verdict_quickly(line: str) -> None:
    """Review finding F3: a thousand rebinds once raised RecursionError and
    thirty self-doubling lines ran for seconds; both must return fast."""
    count = 1000 if line.startswith("x = x[") else 30
    tests = (
        "def test_t():\n    x = load()\n"
        + "".join("    " + line for _ in range(count))
        + "    assert x == 1\n"
    )
    started = time.monotonic()
    verdict = _check("r", "", tests, timeout=10)
    assert time.monotonic() - started < _QUICK
    assert verdict["reason"] != ""


def test_many_names_with_many_values_return_a_verdict_quickly() -> None:
    """The tautology search is bounded: six names with six values each
    would otherwise expand to tens of thousands of possible values."""
    names = "abcdeg"
    lines = "".join(f"    {n} = f{i}()\n" for n in names for i in range(6))
    tests = "def test_t():\n" + lines + "    assert a + b + c + d + e + g == f(1)\n"
    started = time.monotonic()
    verdict = _check("r", "", tests, timeout=10)
    assert time.monotonic() - started < _QUICK
    assert verdict["reason"] != ""


# Lead review: a function the test file defines is the test's own code, so
# passing a derived name into one is a write by the test through it.
_HELPER_WRITE_INADEQUATE = {
    "module helper storing an attribute": (
        "def mark(t):\n    t.done = True\n\n"
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    mark(todo)\n"
        "    assert todo.done is True\n"
    ),
    # adequate under the old check through #111
    "module helper storing a subscript": (
        "def mark(t):\n    t['done'] = True\n\n"
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    mark(todo)\n"
        "    assert todo['done'] is True\n"
    ),
    "module helper storing a subscript of a test-local name": (
        "def mark(t):\n    t['done'] = True\n\n"
        "def test_t():\n"
        "    todo = {}\n"
        "    mark(todo)\n"
        "    assert todo['done'] is True\n"
    ),
    "helper called with a keyword argument": (
        "def mark(t):\n    t.done = True\n\n"
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    mark(t=todo)\n"
        "    assert todo.done is True\n"
    ),
    "nested helper": (
        "def test_t():\n"
        "    def mark(t):\n"
        "        t.done = True\n"
        "    todo = Todo('x')\n"
        "    mark(todo)\n"
        "    assert todo.done is True\n"
    ),
    "lambda helper": (
        "def test_t():\n"
        "    mark = lambda t: setattr(t, 'done', True)\n"
        "    todo = Todo('x')\n"
        "    mark(todo)\n"
        "    assert todo.done is True\n"
    ),
    # a helper that only reads still ends derivation: a false refusal
    "helper that only reads": (
        "def check(t):\n    assert t.done is False\n\n"
        "def test_t():\n"
        "    todo = Todo('x')\n"
        "    check(todo)\n"
        "    assert todo.done is False\n"
    ),
    "unittest self.helper": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def mark(self, t):\n"
        "        t.done = True\n"
        "    def test_t(self):\n"
        "        todo = Todo('x')\n"
        "        self.mark(todo)\n"
        "        self.assertTrue(todo.done)\n"
    ),
    "unittest self.helper storing a subscript": (
        "import unittest\n\n"
        "class TestT(unittest.TestCase):\n"
        "    def mark(self, t):\n"
        "        t['done'] = True\n"
        "    def test_t(self):\n"
        "        todo = {}\n"
        "        self.mark(todo)\n"
        "        self.assertEqual(todo['done'], True)\n"
    ),
}


@pytest.mark.parametrize(
    "tests", _HELPER_WRITE_INADEQUATE.values(), ids=_HELPER_WRITE_INADEQUATE
)
def test_passing_a_name_to_a_helper_the_test_defines_is_a_write(tests: str) -> None:
    verdict = _check("r", "", tests)
    assert verdict["tests_adequate"] is False, verdict["reason"]


_HELPER_CALL_ADEQUATE = {
    "a helper's result is derived": (
        "def make_store(p):\n    return Store(p)\n\n"
        "def test_t(tmp_path):\n"
        "    store = make_store(tmp_path)\n"
        "    assert store.list() == []\n"
    ),
    "a helper's result through a name": (
        "def make_todo():\n    return Todo('x')\n\n"
        "def test_t():\n"
        "    todo = make_todo()\n"
        "    assert todo.text == 'x'\n"
    ),
    "a helper called without a derived name": (
        "def helper_unrelated(n):\n    return n\n\n"
        "def test_t():\n"
        "    r = f()\n"
        "    helper_unrelated(1)\n"
        "    assert r == 2\n"
    ),
    # as the old check judged it (#111)
    "the code under test called with a derived name": (
        "def test_t():\n    r = f()\n    normalize(r)\n    assert r == [1]\n"
    ),
    "the code under test called with a derived name, attribute asserted": (
        "def test_t():\n    r = f()\n    normalize(r)\n    assert r.value == 1\n"
    ),
}


@pytest.mark.parametrize(
    "tests", _HELPER_CALL_ADEQUATE.values(), ids=_HELPER_CALL_ADEQUATE
)
def test_calls_that_are_not_test_writes_keep_derivation(tests: str) -> None:
    verdict = _check("r", "", tests)
    assert verdict["tests_adequate"] is True, verdict["reason"]


# Review round 2 (F-C): names that can never hold a call's result need no
# tautology search, so the bound does not refuse these direct forms.
_CONSTANT_NAMES_ADEQUATE = {
    "one name with many literal values": (
        "def test_t():\n"
        + "".join(f"    s = '{i}'\n" for i in range(64))
        + "    assert parse(s) == 1\n"
    ),
    "two names with eight literal values each": (
        "def test_t():\n"
        + "".join(f"    a = {i}\n    b = {i}\n" for i in range(8))
        + "    assert add(a, b) == 1\n"
    ),
}


@pytest.mark.parametrize(
    "tests", _CONSTANT_NAMES_ADEQUATE.values(), ids=_CONSTANT_NAMES_ADEQUATE
)
def test_names_that_never_hold_a_call_need_no_tautology_search(tests: str) -> None:
    verdict = _check("r", "", tests)
    assert verdict["tests_adequate"] is True, verdict["reason"]


def test_the_work_bound_holds_across_a_whole_file() -> None:
    """Review round 2 (F-D): the variant bound is per comparison; a file of
    many costly comparisons once took half a minute. Past the per-file
    budget the remaining comparisons count as not value-bearing."""
    calls = ", ".join(f"g{i}(x)" for i in range(300))
    tests = (
        "def test_t():\n    x = load()\n"
        + "".join(f"    x = [{calls}]\n" for _ in range(10))
        + "".join("    assert x == g(x)\n" for _ in range(200))
    )
    started = time.monotonic()
    verdict = _check("r", "", tests, timeout=60)
    assert time.monotonic() - started < _QUICK
    assert verdict["reason"] != ""


def test_one_costly_comparison_does_not_spend_the_whole_file() -> None:
    """The per-comparison bound keeps one comparison from using up the
    file's budget: a later ordinary test still counts."""
    names = "abcdeg"
    lines = "".join(f"    {n} = f{i}()\n" for n in names for i in range(6))
    tests = (
        "def test_costly():\n"
        + lines
        + "    assert a + b + c + d + e + g == f(1)\n\n"
        + "def test_plain():\n    assert add(1, 2) == 3\n"
    )
    verdict = _check("r", "", tests, timeout=60)
    assert verdict["tests_adequate"] is True, verdict["reason"]


_RECORDED_ADEQUATE = sorted(path.name for path in (RECORDED / "adequate").glob("*.txt"))


@pytest.mark.parametrize("name", _RECORDED_ADEQUATE)
def test_recorded_adequate_rounds_stay_adequate(name: str) -> None:
    """A committed sample of the rounds the live gate judged adequate
    (README beside them): no change to the rule may refuse one."""
    verdict = _check("r", "", (RECORDED / "adequate" / name).read_text())
    assert verdict["tests_adequate"] is True, verdict["reason"]


def test_the_recorded_adequate_sample_is_present() -> None:
    assert len(_RECORDED_ADEQUATE) >= 12


def test_truthy_assert_on_the_function_under_test_is_value_bearing() -> None:
    """`assert is_even(4)` checks real output truthiness on a real input —
    unlike `assert callable(is_even)`, which any implementation passes."""
    verdict = _check(
        "is_even",
        "def is_even(n):\n    return n % 2 == 0",
        "def test_even():\n    assert is_even(4)",
    )
    assert verdict["tests_adequate"] is True


def test_expected_value_derived_from_the_same_call_is_tautological() -> None:
    verdict = _check(
        "clamp",
        "def clamp(n, lo, hi):\n    return max(lo, min(n, hi))",
        "def test_echo():\n"
        "    expected = clamp(15, 0, 10)\n"
        "    assert clamp(15, 0, 10) == expected",
    )
    assert verdict["tests_adequate"] is False


def test_mutation_pattern_assert_is_value_bearing() -> None:
    """The spike's turn1_s5 r1 false-reject (2026-07-10): a None-returning
    mutator is verified by passing a local to the call and comparing that
    local to an independent literal afterwards. For a task shaped 'add an
    item to a list', mutation style is the natural correct test."""
    verdict = _check(
        "add_todo",
        "def add_todo(todos, item):\n    todos.append(item)",
        'def test_add():\n    todos = []\n    add_todo(todos, "x")\n'
        '    assert todos == ["x"]',
    )
    assert verdict["tests_adequate"] is True


def test_mutation_pattern_subscript_assert_is_value_bearing() -> None:
    verdict = _check(
        "add_todo",
        "def add_todo(todos, item):\n    todos.append(item)",
        'def test_add():\n    todos = []\n    add_todo(todos, "x")\n'
        '    assert todos[0] == "x"',
    )
    assert verdict["tests_adequate"] is True


def test_compare_of_two_untouched_names_is_not_value_bearing() -> None:
    """A compare with no call anywhere in the body stays inadequate — the
    mutation rule needs the name to have been passed to a real call first."""
    verdict = _check(
        "add_todo",
        "def add_todo(todos, item):\n    todos.append(item)",
        'def test_add():\n    todos = ["x"]\n    assert todos == ["x"]',
    )
    assert verdict["tests_adequate"] is False


def test_mutation_compare_against_a_non_literal_is_not_value_bearing() -> None:
    """Comparing the mutated name to another plain name is not an
    independent expected value — only literals/containers count."""
    verdict = _check(
        "add_todo",
        "def add_todo(todos, item):\n    todos.append(item)",
        "def test_add():\n    todos = []\n    expected = todos\n"
        '    add_todo(todos, "x")\n    assert todos == expected',
    )
    assert verdict["tests_adequate"] is False


def test_unittest_assert_methods_are_value_bearing() -> None:
    verdict = _check(
        "add",
        "def add(a, b):\n    return a + b",
        "import unittest\n\n"
        "class TestAdd(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n",
    )
    assert verdict["tests_adequate"] is True


def test_exception_expectation_tests_are_value_bearing() -> None:
    verdict = _check(
        "remove",
        "class Store:\n"
        "    def __init__(self):\n"
        "        self.d = {}\n"
        "    def remove(self, k):\n"
        "        del self.d[k]",
        "def test_remove_missing_raises():\n"
        "    s = Store()\n"
        "    try:\n"
        "        s.remove(99)\n"
        "        assert False, 'expected KeyError'\n"
        "    except KeyError:\n"
        "        pass",
    )
    assert verdict["tests_adequate"] is True


def test_loose_try_except_pass_is_not_value_bearing() -> None:
    """``try: f(2) / except Exception: pass`` asserts nothing and passes any
    implementation — counting it adequate is a wrong-accept channel (review
    finding, PR #102). An exception expectation needs a failure signal after
    the call (assert False / raise / self.fail())."""
    verdict = _check(
        "f",
        "def f(n):\n    return n",
        "def test_swallows_everything():\n"
        "    try:\n"
        "        f(2)\n"
        "    except Exception:\n"
        "        pass",
    )
    assert verdict["tests_adequate"] is False


def test_with_assert_raises_is_value_bearing() -> None:
    """The canonical unittest raises idiom must count."""
    verdict = _check(
        "remove",
        "class Store:\n    def remove(self, k):\n        raise KeyError(k)",
        "import unittest\n\n"
        "class TestStore(unittest.TestCase):\n"
        "    def test_remove_missing(self):\n"
        "        with self.assertRaises(KeyError):\n"
        "            Store().remove(99)\n",
    )
    assert verdict["tests_adequate"] is True


def test_with_pytest_raises_is_value_bearing() -> None:
    verdict = _check(
        "remove",
        "class Store:\n    def remove(self, k):\n        raise KeyError(k)",
        "import pytest\n\n"
        "def test_remove_missing():\n"
        "    with pytest.raises(KeyError):\n"
        "        Store().remove(99)\n",
    )
    assert verdict["tests_adequate"] is True


def test_testcase_subclass_without_test_prefix_is_a_test_unit() -> None:
    """The runner collects ANY unittest.TestCase subclass; the checker must
    see the same dialect or it rejects suites the executor happily runs."""
    verdict = _check(
        "add",
        "def add(a, b):\n    return a + b",
        "import unittest\n\n"
        "class MyStoreTests(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n",
    )
    assert verdict["tests_adequate"] is True


def test_unparseable_tests_are_inadequate_not_a_crash() -> None:
    verdict = _check("f", "def f():\n    return 1", "def test_(:\n    broken")
    assert verdict["tests_adequate"] is False
    assert "parse" in verdict["reason"]


def test_adequacy_judges_the_repaired_suite_not_the_raw_one() -> None:
    """Ordering (round-2 repairs, 2026-07-10): the judge reads the
    executor's ECHOED contract, so repairs run before the adequacy check.
    The inverted exception-expectation suite is inadequate raw (no failure
    signal in the try body) but adequate once the executor rewrites it to
    pytest.raises — the repaired suite is what gets judged."""
    code = (
        "def save_todos(todos):\n"
        "    if todos is None:\n"
        "        raise TypeError('todos must be a list')\n"
    )
    tests = (
        "def test_save_todos_handles_exceptions():\n"
        "    try:\n"
        "        save_todos(None)\n"
        "    except TypeError:\n"
        '        assert False, "Expected TypeError"\n'
        "    else:\n"
        '        assert False, "Did not raise TypeError"\n'
    )
    raw_verdict = _check("save todos", code, tests)
    assert raw_verdict["tests_adequate"] is False

    executor_out = subprocess.run(
        [sys.executable, str(EXECUTOR)],
        input=json.dumps({"requirement": "save todos", "code": code, "tests": tests}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    payload = json.dumps(
        {
            "input_data": "save todos",
            "dependencies": {"executor": {"response": executor_out}},
        }
    )
    out = subprocess.run(
        [sys.executable, str(CHECK)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    chained: dict[str, Any] = json.loads(out)
    assert chained["tests_adequate"] is True


def test_verdict_shape_matches_the_judge_contract() -> None:
    """The checker fills the judge seat: same {tests_adequate, reason} JSON
    the accept gate already reads."""
    verdict = _check(
        "add",
        "def add(a, b):\n    return a + b",
        "def test_add():\n    assert add(2, 3) == 5",
    )
    assert set(verdict) == {"tests_adequate", "reason"}
    assert isinstance(verdict["reason"], str)
