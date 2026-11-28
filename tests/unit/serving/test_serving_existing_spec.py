"""Unit pins for the ``spec`` node and the router that reads it (#182).

The node answers a held input only when the turn is fix-led, the target's one
test file is in view in full, and the file has a test that fails against the
target as the workspace has it. Every other shape is the empty answer, so the
router keeps today's path. Whole turns are pinned in
``tests/unit/web/test_serving_existing_tests_spec_chain.py``.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llm_orc.core.config.ensemble_config import EnsembleLoader

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
SPEC = SCRIPTS / "existing_spec.py"
ROUTE = SCRIPTS / "route_round.py"

MARKER = "[HELD TESTS: round 1 spec; regenerate ONLY the code]"
BUGGY = "def scale(values, factor):\n    return [v * factor for v in values]\n"
RED = (
    "import pytest\n\nfrom buggy import scale\n\n\n"
    "def test_scale_empty_raises():\n"
    '    with pytest.raises(ValueError, match="no values"):\n'
    "        scale([], 2)\n"
)
OTHER_RED = "def test_other():\n    assert 1 == 2\n"


def _block(path: str, body: str, variant: str = "") -> str:
    lines = "".join(f"  {line}\n" for line in body.splitlines())
    return f"assistant: [read {path}{variant}]\n{lines}"


def _input(blocks: list[str], ask: str = "fix the bug in buggy.py") -> str:
    return "Conversation so far:\n" + "".join(blocks) + f"\nCurrent request: {ask}"


def _spec(text: str) -> str:
    out = subprocess.run(
        [sys.executable, str(SPEC)],
        input=json.dumps({"input_data": text}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    held: str = json.loads(out)["held_input"]
    return held


def test_a_red_test_file_in_view_gives_the_held_input() -> None:
    held = _spec(_input([_block("buggy.py", BUGGY), _block("test_buggy.py", RED)]))

    assert MARKER in held
    assert "def test_scale_empty_raises" in held.split(MARKER)[1]
    assert "test_scale_empty_raises" in held.split(MARKER)[0].split("Current")[1]


def test_absolute_headers_resolve_to_the_same_files() -> None:
    blocks = [
        _block("/w/proj/buggy.py", BUGGY),
        _block("/w/proj/test_buggy.py", RED),
    ]

    assert MARKER in _spec(_input(blocks))


def test_two_test_files_that_match_are_not_guessed_between() -> None:
    blocks = [
        _block("buggy.py", BUGGY),
        _block("test_buggy.py", RED),
        _block("tests/test_buggy.py", OTHER_RED),
    ]

    assert _spec(_input(blocks)) == ""


def test_two_targets_with_the_same_basename_are_not_guessed_between() -> None:
    blocks = [
        _block("buggy.py", BUGGY),
        _block("lib/buggy.py", BUGGY),
        _block("test_buggy.py", RED),
    ]

    assert _spec(_input(blocks)) == ""


def test_a_test_file_whose_latest_read_was_cut_is_not_in_view_in_full() -> None:
    blocks = [
        _block("buggy.py", BUGGY),
        _block("test_buggy.py", RED),
        _block("test_buggy.py", RED, " (truncated)"),
    ]

    assert _spec(_input(blocks)) == ""


def test_a_test_file_that_cannot_import_pytest_is_not_runnable() -> None:
    broken = "raise ImportError('no pytest here')\n"
    blocks = [
        _block("buggy.py", BUGGY),
        _block("test_buggy.py", RED),
        _block("pytest.py", broken),
    ]

    assert _spec(_input(blocks)) == ""


def test_a_round_input_that_already_holds_tests_is_left_alone() -> None:
    blocks = [_block("buggy.py", BUGGY), _block("test_buggy.py", RED)]
    text = _input(blocks) + f"\n\n{MARKER}\n```python\npass\n```"

    assert _spec(text) == ""


def test_a_fix_ask_about_tests_is_left_alone() -> None:
    blocks = [_block("buggy.py", BUGGY), _block("test_buggy.py", RED)]

    assert _spec(_input(blocks, "fix the tests for buggy.py")) == ""
    assert _spec(_input(blocks, "add a halve function to buggy.py")) == ""


def _route(payload: dict[str, Any]) -> dict[str, Any]:
    out = subprocess.run(
        [sys.executable, str(ROUTE)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result: dict[str, Any] = json.loads(out)
    return result


def _spec_dep(held: str) -> dict[str, Any]:
    return {"spec": {"response": json.dumps({"held_input": held}), "status": "success"}}


def test_the_router_sends_a_spec_held_input_to_the_held_round() -> None:
    out = _route(
        {"input_data": "fix it", "dependencies": _spec_dep(f"fix it\n\n{MARKER}\nx")}
    )

    assert out["target"] == "build-code-round"
    assert out["round_input"] == f"fix it\n\n{MARKER}\nx"


def test_the_router_ignores_an_empty_or_failed_spec_node() -> None:
    for deps in (_spec_dep(""), {"spec": {"response": None}}, {}):
        out = _route({"input_data": "fix it", "dependencies": deps})

        assert out == {"target": "build-gated-round", "round_input": "fix it"}


def test_the_shape_runs_the_spec_node_first_and_never_stops_on_its_failure() -> None:
    config = EnsembleLoader().load_from_file(
        str(REPO / ".llm-orc/ensembles/agentic-serving/build-round.yaml")
    )
    agents = {agent.name: agent for agent in config.agents}

    assert agents["spec"].depends_on == []
    assert agents["route"].depends_on == ["spec"]
    assert agents["route"].on_dependency_failure == "run"


def _red_with(body: str) -> str:
    return RED + "\n\n" + body


MARKED = [
    "@pytest.mark.xfail\ndef test_m():\n    assert scale([], 2) == [1]\n",
    '@pytest.mark.skip(reason="x")\ndef test_m():\n    assert scale([], 2) == [1]\n',
    "@pytest.mark.skipif(True, reason='x')\n"
    "def test_m():\n    assert scale([], 2) == [1]\n",
    "def test_m():\n    pytest.skip('x')\n",
    "def test_m():\n    pytest.xfail('x')\n",
    "def test_m():\n    pytest.importorskip('nothing_here')\n",
    "pytestmark = pytest.mark.usefixtures()\n",
]


@pytest.mark.parametrize("marked", MARKED)
def test_a_test_file_with_pytest_marks_the_runner_ignores_is_not_runnable(
    marked: str,
) -> None:
    blocks = [_block("buggy.py", BUGGY), _block("test_buggy.py", _red_with(marked))]

    assert _spec(_input(blocks)) == ""


@pytest.mark.parametrize("path", ["test_buggy.py", "tests/test_buggy.py"])
def test_a_root_targets_test_file_may_sit_beside_it_or_under_tests(path: str) -> None:
    blocks = [_block("buggy.py", BUGGY), _block(path, RED)]

    assert MARKER in _spec(_input(blocks))


@pytest.mark.parametrize(
    "tests",
    [
        "todo/test_storage.py",
        "todo/tests/test_storage.py",
        "tests/test_storage.py",
        "tests/todo/test_storage.py",
    ],
)
def test_a_package_targets_own_test_places_are_accepted(tests: str) -> None:
    red = RED.replace("from buggy import", "from todo.storage import")
    blocks = [_block("todo/storage.py", BUGGY), _block(tests, red)]

    assert MARKER in _spec(_input(blocks, "fix the bug in todo/storage.py"))


@pytest.mark.parametrize(
    "tests",
    [
        "other/proj/test_buggy.py",
        "other/test_buggy.py",
        "tests/other/test_buggy.py",
    ],
)
def test_a_test_file_in_some_other_directory_is_not_the_targets(tests: str) -> None:
    blocks = [_block("buggy.py", BUGGY), _block(tests, RED)]

    assert _spec(_input(blocks)) == ""


def test_a_package_targets_test_file_in_another_package_is_not_its_own() -> None:
    red = RED.replace("from buggy import", "from todo.storage import")
    blocks = [
        _block("todo/storage.py", BUGGY),
        _block("lib/test_storage.py", red),
        _block("tests/lib/test_storage.py", red),
    ]

    assert _spec(_input(blocks, "fix the bug in todo/storage.py")) == ""


def _sandbox(
    monkeypatch: pytest.MonkeyPatch, answer: tuple[bool, str, int, str]
) -> Any:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    existing_spec = importlib.import_module("existing_spec")

    calls: list[str] = []

    def fake(code: str, tests: str, *args: Any) -> tuple[bool, str, int, str]:
        calls.append(tests)
        return answer

    monkeypatch.setattr(existing_spec, "_run_sandboxed", fake)
    return existing_spec, calls


@pytest.mark.parametrize(
    "report",
    [
        "tests failed to load: ModuleNotFoundError",
        "timeout after 15s",
        "aggregate budget exhausted after 45s; 3 of 4 tests not run",
        "runner crashed (exit 1)",
        "unreadable runner output",
        "test_a: failed; …capped at 20 isolated tests",
    ],
)
def test_a_run_that_went_wrong_is_not_a_red_test(
    monkeypatch: pytest.MonkeyPatch, report: str
) -> None:
    module, calls = _sandbox(monkeypatch, (False, report, 1, ""))

    assert module._red_report({"test_buggy.py": RED}, "test_buggy.py") == ""
    assert len(calls) == 1


def test_a_failing_test_report_is_a_red_test(monkeypatch: pytest.MonkeyPatch) -> None:
    module, _calls = _sandbox(monkeypatch, (False, "test_a: boom", 1, ""))

    assert module._red_report({"test_buggy.py": RED}, "test_buggy.py") == "test_a: boom"


def test_a_test_file_with_a_code_fence_is_never_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, calls = _sandbox(monkeypatch, (False, "test_a: boom", 1, ""))
    fenced = RED + '\n\nDOC = """\n```\n"""\n'

    assert module._red_report({"test_buggy.py": fenced}, "test_buggy.py") == ""
    assert calls == []


# --- what the gate judges: the positive shape rule (#182) ---

HEAD = "import pytest\n\nfrom buggy import scale\n\n\n"
RED_TEST = (
    "def test_scale_empty_raises():\n"
    '    with pytest.raises(ValueError, match="no values"):\n'
    "        scale([], 2)\n"
)


def _with(extra: str, *, before: bool = False) -> str:
    if before:
        return HEAD + extra + "\n\n\n" + RED_TEST
    return HEAD + RED_TEST + "\n\n" + extra


HELD_SHAPES = {
    "ladder": HEAD + RED_TEST,
    "tmp-path": _with(
        "def test_writes(tmp_path):\n"
        "    (tmp_path / 'x').write_text('a')\n"
        "    assert (tmp_path / 'x').read_text() == 'a'\n"
    ),
    "docstring": '"""Tests for scale."""\n\n' + HEAD + RED_TEST,
    "plain-import": "import os\n" + HEAD + RED_TEST,
    "helper": _with("def make():\n    return [1, 2]\n", before=True),
    "constants": _with("LIMIT = 3\nNEG = -1\nPAIR = (1, 'a', None, b'x', True)\n"),
    "approx-warns": _with(
        "def test_a():\n    assert 0.1 + 0.2 == pytest.approx(0.3)\n"
    ),
}

NOT_HELD_SHAPES = {
    "assigned-test": _with("def _f():\n    assert 1\n\n\ntest_hidden = _f\n"),
    "globals-loop": _with(
        "for i in range(2):\n    globals()[f'test_{i}'] = lambda: None\n"
    ),
    "autouse": _with(
        "@pytest.fixture(autouse=True)\ndef _guard():\n    yield\n", before=True
    ),
    "usefixtures": _with(
        '@pytest.mark.usefixtures("x")\ndef test_u():\n    assert 1\n'
    ),
    "mutable-state": _with("STATE = []\n", before=True),
    "dict-state": _with("CACHE = {}\n", before=True),
    "class-beside-plain": _with(
        "class TestX:\n    def test_a(self):\n        assert 1\n"
    ),
    "setup-module": _with("def setup_module():\n    pass\n", before=True),
    "setup-function": _with("def setup_function(fn):\n    pass\n", before=True),
    "pytest-hook": _with("def pytest_configure(config):\n    pass\n", before=True),
    "decorated": _with("@staticmethod\ndef test_d():\n    assert 1\n"),
    "async": _with("async def test_a():\n    assert 1\n"),
    "generator": _with("def test_g():\n    yield 1\n"),
    "star-import": "from helpers import *\n" + HEAD + RED_TEST,
    "duplicate": _with(RED_TEST),
    "from-pytest": "from pytest import skip\n" + HEAD + RED_TEST,
    "from-pytest-mark": "from pytest import mark\n" + HEAD + RED_TEST,
    "conftest-import": "import conftest\n" + HEAD + RED_TEST,
    "fixture-param": _with("def test_m(monkeypatch):\n    assert monkeypatch\n"),
    "default-param": _with("def test_d(x=1):\n    assert x\n"),
    "varargs": _with("def test_v(*args):\n    assert 1\n"),
    "request": _with("def test_r():\n    request = 1\n    assert request\n"),
    "file-use": _with("def test_f():\n    assert __file__\n"),
    "name-use": _with("def test_n():\n    assert __name__\n"),
    "global-stmt": _with("def test_g():\n    global X\n    X = 1\n"),
    "globals-call": _with("def test_g():\n    assert globals()\n"),
    "setattr": _with("def test_s():\n    setattr(scale, 'x', 1)\n"),
    "pytest-fail": _with("def test_p():\n    pytest.fail('x')\n"),
    "pytest-param": _with("def test_p():\n    pytest.param(1)\n"),
    "pytest-skip-call": _with("def test_s():\n    pytest.skip('x')\n"),
    "pytest-alias": _with("def test_a():\n    p = pytest\n    assert p\n"),
    "module-call": _with("print('x')\n"),
    "module-if": _with("if True:\n    pass\n"),
    "module-with": _with("with open('x') as f:\n    pass\n"),
    "module-augassign": _with("N = 1\nN += 1\n", before=True),
    "module-del": _with("del scale\n"),
    "test-named-constant": _with("test_value = 1\n"),
    "pytestmark": _with("pytestmark = 1\n", before=True),
    "dunder-test": _with("__test__ = False\n", before=True),
    "unnamed-test-prefix": _with("def testing():\n    assert 1\n"),
    "nested-from-pytest": _with(
        "def test_i():\n    from pytest import skip\n    skip('x')\n"
    ),
    "relative-import": "from . import thing\n" + HEAD + RED_TEST,
    "mark-in-body": _with("def test_m():\n    pytest.mark.xfail\n"),
}


@pytest.mark.parametrize("tests", HELD_SHAPES.values(), ids=list(HELD_SHAPES))
def test_a_file_in_a_shape_the_gate_judges_like_pytest_is_held(tests: str) -> None:
    blocks = [_block("buggy.py", BUGGY), _block("test_buggy.py", tests)]

    assert MARKER in _spec(_input(blocks))


@pytest.mark.parametrize("tests", NOT_HELD_SHAPES.values(), ids=list(NOT_HELD_SHAPES))
def test_any_other_shape_is_not_judged_by_this_gate(tests: str) -> None:
    blocks = [_block("buggy.py", BUGGY), _block("test_buggy.py", tests)]

    assert _spec(_input(blocks)) == ""


@pytest.mark.parametrize(
    "conftest",
    ["conftest.py", "tests/conftest.py"],
)
def test_a_conftest_on_the_path_to_the_test_file_means_not_held(
    conftest: str,
) -> None:
    blocks = [
        _block("buggy.py", BUGGY),
        _block("tests/test_buggy.py", HEAD + RED_TEST),
        _block(conftest, "import pytest\n"),
    ]

    assert _spec(_input(blocks)) == ""


def test_a_conftest_elsewhere_does_not_matter() -> None:
    blocks = [
        _block("buggy.py", BUGGY),
        _block("test_buggy.py", HEAD + RED_TEST),
        _block("other/conftest.py", "import pytest\n"),
    ]

    assert MARKER in _spec(_input(blocks))


def test_a_conftest_in_the_glob_listing_means_not_held() -> None:
    listing = "assistant: [globbed **/*.py]\n  /w/buggy.py\n  /w/conftest.py\n"
    blocks = [
        _block("buggy.py", BUGGY),
        _block("test_buggy.py", HEAD + RED_TEST),
        listing,
    ]

    assert _spec(_input(blocks)) == ""


def test_the_fixtures_the_gate_allows_are_the_runners_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = importlib.import_module("existing_spec")
    runner = importlib.import_module("accept_executor_runner")

    assert module._GATE_FIXTURES == frozenset(runner._FIXTURES)


def test_a_star_import_that_resolves_is_still_not_judged() -> None:
    tests = "from helpers import *\n" + HEAD + RED_TEST
    blocks = [
        _block("buggy.py", BUGGY),
        _block("helpers.py", "def make():\n    return []\n"),
        _block("test_buggy.py", tests),
    ]

    assert _spec(_input(blocks)) == ""


# --- the rule itself, without a sandbox run (#182) ---


def _judged(monkeypatch: pytest.MonkeyPatch, tests: str) -> bool:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = importlib.import_module("existing_spec")
    judged: bool = module._is_judged_like_pytest(tests)
    return judged


def _fn(signature: str) -> str:
    return f"def {signature}:\n    assert 1\n"


RULE_HELD = {
    "immutable-default-helper": "def _bag(x=1, y=(1, 'a'), z=None):\n    return x\n",
    "kwonly-default-helper": "def _bag(*, x='a'):\n    return x\n",
    "tuple-constant": "X = (1, (2, 'a'), None)\n",
    "string-first": '"""doc"""\nX = 1\n',
    "plain-import-pytest": "import pytest\n",
    "plain-from-import": "from buggy import scale\n",
}
RULE_NOT_HELD = {
    "pytest-plugins": "pytest_plugins = 'x'\n",
    "collect-ignore": "collect_ignore = 'x'\n",
    "collect-ignore-glob": "collect_ignore_glob = 'x'\n",
    "setup-function-constant": "setup_function = 1\n",
    "setup-module-constant": "setup_module = 1\n",
    "setup-method-constant": "setup_method = 1\n",
    "teardown-constant": "teardown_function = 1\n",
    "setup-constant": "setup = 1\n",
    "pytest-hook-constant": "pytest_configure = 1\n",
    "setup-method-def": "def setup_method(self):\n    pass\n",
    "teardown-method-def": "def teardown_method(self):\n    pass\n",
    "mutable-default-list": "def _bag(x=[]):\n    return x\n",
    "mutable-default-dict": "def _bag(x={}):\n    return x\n",
    "mutable-kwonly-default": "def _bag(*, x=[]):\n    return x\n",
    "call-default": "def _bag(x=dict()):\n    return x\n",
    "attribute-assignment": "import buggy\n\nbuggy.X = 1\n",
    "subscript-assignment": "D = 1\nD['k'] = 1\n",
    "tuple-with-list": "X = (1, [2])\n",
    "tuple-with-call": "X = (1, len('a'))\n",
    "multi-target": "a = b = 1\n",
    "tuple-target": "a, b = 1, 2\n",
    "second-assignment": "X = 1\nX = 2\n",
    "annotated-assignment": "X: int = 1\n",
    "later-string": "X = 1\n'a note'\n",
    "request-parameter-helper": "def h(request):\n    return 1\n",
    "banned-parameter-helper": "def h(vars):\n    return 1\n",
    "import-pytest-submodule": "import pytest.mark\n",
    "relative-import": "from . import helpers\n",
    "relative-from-import": "from .helpers import make\n",
    "test-default": _fn("test_a(x=1)"),
    "test-tmp-path-default": _fn("test_a(tmp_path=None)"),
    "test-kwargs": _fn("test_a(**kw)"),
    "test-varargs": _fn("test_a(*args)"),
    "test-kwonly": _fn("test_a(*, tmp_path)"),
    "test-posonly": _fn("test_a(tmp_path, /)"),
    "test-unknown-fixture": _fn("test_a(capsys)"),
    "test-two-tmp-paths": _fn("test_a(tmp_path, tmp_path)"),
}


@pytest.mark.parametrize("tests", RULE_HELD.values(), ids=list(RULE_HELD))
def test_the_rule_accepts(monkeypatch: pytest.MonkeyPatch, tests: str) -> None:
    assert _judged(monkeypatch, tests)


@pytest.mark.parametrize("tests", RULE_NOT_HELD.values(), ids=list(RULE_NOT_HELD))
def test_the_rule_refuses(monkeypatch: pytest.MonkeyPatch, tests: str) -> None:
    assert not _judged(monkeypatch, tests)


@pytest.mark.parametrize(
    "path",
    ["./tests/conftest.py", "tests/sub/../conftest.py", "./conftest.py"],
)
def test_a_listing_path_is_normalized_before_the_conftest_check(path: str) -> None:
    listing = f"assistant: [globbed **/*.py]\n  buggy.py\n  {path}\n"
    blocks = [
        _block("buggy.py", BUGGY),
        _block("tests/test_buggy.py", HEAD + RED_TEST),
        listing,
    ]

    assert _spec(_input(blocks)) == ""


def test_a_listing_path_that_leaves_the_workspace_is_no_conftest_on_the_path() -> None:
    listing = "assistant: [globbed **/*.py]\n  buggy.py\n  ../elsewhere/conftest.py\n"
    blocks = [
        _block("buggy.py", BUGGY),
        _block("test_buggy.py", HEAD + RED_TEST),
        listing,
    ]

    assert MARKER in _spec(_input(blocks))


def test_a_truncated_listing_cannot_rule_out_a_conftest() -> None:
    listing = "assistant: [globbed **/*.py (truncated)]\n  buggy.py\n  test_buggy.py\n"
    blocks = [
        _block("buggy.py", BUGGY),
        _block("test_buggy.py", HEAD + RED_TEST),
        listing,
    ]

    assert _spec(_input(blocks)) == ""


def test_a_complete_listing_without_a_conftest_leaves_the_file_held() -> None:
    listing = "assistant: [globbed **/*.py]\n  buggy.py\n  test_buggy.py\n"
    blocks = [
        _block("buggy.py", BUGGY),
        _block("test_buggy.py", HEAD + RED_TEST),
        listing,
    ]

    assert MARKER in _spec(_input(blocks))


def test_known_divergence_a_file_sharing_state_between_tests_is_held() -> None:
    # KNOWN DIVERGENCE, pinned so a change is deliberate: the gate runs each
    # test in its own process, pytest runs them in one. This file passes the
    # gate with a fixed target and fails under pytest (see the verbatim test
    # of the same name). The delegated pytest run after the write is the judge.
    tests = (
        "import pytest\n\nimport buggy\n\n\n"
        "def test_registers():\n    buggy.REGISTRY.append(1)\n\n\n"
        "def test_registry_is_empty():\n    assert buggy.REGISTRY == []\n\n\n"
        + RED_TEST.replace("scale(", "buggy.scale(")
    )
    target = "REGISTRY = []\n\n\n" + BUGGY
    blocks = [_block("buggy.py", target), _block("test_buggy.py", tests)]

    assert MARKER in _spec(_input(blocks))


# --- the test file must be about the target (#182) ---

ABOUT_BODY = "\n\ndef test_f():\n    assert 1 == 2\n"
MONOREPO = [_block("a/x.py", BUGGY), _block("b/x.py", BUGGY)]


def _monorepo_spec(imports: str) -> str:
    blocks = [*MONOREPO, _block("tests/test_x.py", imports + ABOUT_BODY)]
    return _spec(_input(blocks, "fix the bug in a/x.py"))


@pytest.mark.parametrize(
    "imports",
    [
        "import a.x",
        "import a.x as m",
        "from a.x import scale",
        "from a import x",
        "import pytest\nfrom a.x import scale",
    ],
)
def test_a_test_file_that_imports_the_target_is_held(imports: str) -> None:
    assert MARKER in _monorepo_spec(imports)


@pytest.mark.parametrize(
    "imports",
    [
        "from b.x import scale",
        "import x",
        "from b import x",
        "import json",
        "",
    ],
)
def test_a_test_file_that_does_not_import_the_target_is_not_held(
    imports: str,
) -> None:
    assert _monorepo_spec(imports) == ""
