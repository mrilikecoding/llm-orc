"""``llm-orc scripts test``: what it takes, and what it prints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from llm_orc.cli import cli

pytestmark = pytest.mark.usefixtures("restored_signal_handlers")


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "project"
    (root / ".llm-orc" / "scripts").mkdir(parents=True)
    monkeypatch.chdir(root)
    return root


def _test(*arguments: str) -> Result:
    return CliRunner().invoke(cli, ["scripts", "test", *arguments])


def _echo(path: Path) -> Path:
    path.write_text(
        "import sys\nprint(sys.stdin.read())\nprint('noted', file=sys.stderr)\n"
    )
    return path


def test_an_absolute_path_runs_and_both_streams_are_shown(project: Path) -> None:
    script = _echo(project.parent / "outside.py")

    result = _test(str(script))

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[0] == str(script)
    assert json.loads(result.stdout.splitlines()[1])["input"] == ""
    assert result.stderr == "noted\n"


@pytest.mark.parametrize("parameters", ["[1]", "{", '"a"'])
def test_parameters_that_are_not_an_object_are_refused(
    project: Path, parameters: str
) -> None:
    _echo(project / ".llm-orc" / "scripts" / "s.py")

    result = _test("s.py", "--parameters", parameters)

    assert result.exit_code == 1, result.output
    assert result.stdout == ""


@pytest.mark.parametrize("name", ["cat/nope.py", "primitives/nope.py"])
def test_a_name_not_found_says_where_the_search_started(
    project: Path, name: str
) -> None:
    result = _test(name)

    assert result.exit_code == 1, result.output
    assert result.stderr == (
        f"Error: Script not found: {name} (searched from {project})\n"
    )


def test_an_absolute_path_not_found_names_no_folder(project: Path) -> None:
    missing = str(project / "nope.py")

    result = _test(missing)

    assert result.exit_code == 1, result.output
    assert result.stderr == f"Error: Script not found: {missing}\n"


def test_an_empty_name_is_not_a_file(project: Path) -> None:
    result = _test("")

    assert result.exit_code == 1, result.output
    assert "shell text" in result.output


def test_a_name_too_long_for_the_file_system_is_a_message(project: Path) -> None:
    result = _test(f"cat/{'a' * 4000}.py")

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)


@pytest.mark.parametrize(
    "text",
    [
        "print('words')",
        "",
        "print('[1, 2]')",
        "print('{\"success\": true}')",
    ],
)
def test_a_script_a_run_accepts_exits_0_with_nothing_added(
    project: Path, text: str
) -> None:
    (project / ".llm-orc" / "scripts" / "s.py").write_text(text)

    result = _test("s.py")

    assert result.exit_code == 0, result.output
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("text", "stderr"),
    [
        (
            "print('{\"success\": false}')",
            "Failed: the script reports failure\n",
        ),
        (
            "print('{\"success\": null}')",
            "Failed: the script reports failure\n",
        ),
        ('print(\'{"error": "x"}\')', "Failed: the script reports failure\n"),
        ("print('{\"success\": true}')\nraise SystemExit(3)", "Failed: exit code 3\n"),
        ("raise SystemExit(3)", "Failed: exit code 3\n"),
        (
            "import sys\nsys.stderr.write('half')\nraise SystemExit(3)",
            "half\nFailed: exit code 3\n",
        ),
        (
            "print('{\"success\": false}', end='')",
            "\nFailed: the script reports failure\n",
        ),
    ],
)
def test_a_script_that_fails_exits_1_and_says_why_last(
    project: Path, text: str, stderr: str
) -> None:
    (project / ".llm-orc" / "scripts" / "s.py").write_text(text)

    result = _test("s.py")

    assert result.exit_code == 1, result.output
    assert result.stderr == stderr
