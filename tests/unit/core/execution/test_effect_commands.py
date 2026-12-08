"""The closed registry of commands a client effect may ask the client to run."""

from __future__ import annotations

from typing import Any

import pytest

from llm_orc.core.execution.effect_commands import (
    COMMANDS,
    EffectCommandError,
    render,
)

INJECTIONS = [
    "a; rm -rf /",
    "a$(id)",
    "a`id`",
    "a b",
    'a"b',
    "a'b",
    "a|b",
    "a&b",
    "a\nb",
    "../etc/passwd",
    "a/../b",
    "..",
    "/etc/passwd",
    "~",
    "~/x",
    "--fix",
    "-x",
    "src/-x",
    "src/--fix",
    "",
    "a\\b",
    "a::b",
    "tests/тest.py",  # a Cyrillic look-alike for "t"
    "t​est.py",  # zero width space
    "．．/x",  # fullwidth dots
]


class TestRender:
    def test_pytest_without_paths_is_exactly_pytest_q(self) -> None:
        assert render("pytest", {}) == "pytest -q"

    def test_pytest_with_paths(self) -> None:
        params = {"paths": ["tests/test_a.py", "tests/b"]}
        assert render("pytest", params) == "pytest -q tests/test_a.py tests/b"

    def test_ruff_check_without_paths_checks_the_project(self) -> None:
        assert render("ruff_check", {}) == "ruff check ."

    def test_ruff_check_with_empty_paths_checks_the_project(self) -> None:
        assert render("ruff_check", {"paths": []}) == "ruff check ."

    def test_ruff_check_with_paths(self) -> None:
        assert render("ruff_check", {"paths": ["src", "./a_b-c.py"]}) == (
            "ruff check src ./a_b-c.py"
        )

    def test_the_registry_holds_exactly_three_commands(self) -> None:
        assert sorted(COMMANDS) == ["overlay_pytest", "pytest", "ruff_check"]


class TestRefusals:
    @pytest.mark.parametrize("path", INJECTIONS)
    @pytest.mark.parametrize("command", ["pytest", "ruff_check"])
    def test_a_path_outside_the_alphabet_is_refused(
        self, command: str, path: str
    ) -> None:
        with pytest.raises(EffectCommandError, match="paths"):
            render(command, {"paths": ["ok.py", path]})

    @pytest.mark.parametrize("value", [None, 3, 1.5, True, {"a": 1}, ["a"], b"a"])
    def test_a_non_string_path_is_refused(self, value: Any) -> None:
        with pytest.raises(EffectCommandError, match="paths"):
            render("pytest", {"paths": [value]})

    @pytest.mark.parametrize("value", ["tests", None, 3, {"a": 1}])
    def test_paths_must_be_a_list(self, value: Any) -> None:
        with pytest.raises(EffectCommandError, match="list"):
            render("pytest", {"paths": value})

    def test_a_very_long_list_is_refused(self) -> None:
        with pytest.raises(EffectCommandError, match="at most"):
            render("pytest", {"paths": [f"t{i}.py" for i in range(1000)]})

    def test_a_very_long_path_is_refused(self) -> None:
        with pytest.raises(EffectCommandError, match="at most"):
            render("pytest", {"paths": ["a" * 5000]})

    def test_an_unknown_parameter_is_refused(self) -> None:
        with pytest.raises(EffectCommandError, match="unknown parameter"):
            render("pytest", {"paths": [], "flags": ["-x"]})

    def test_params_must_be_a_mapping(self) -> None:
        with pytest.raises(EffectCommandError, match="mapping"):
            render("pytest", ["tests"])  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", ["bash", "", "PYTEST", "pytest -x", "ruff"])
    def test_an_unknown_command_is_refused(self, name: str) -> None:
        with pytest.raises(EffectCommandError, match="unknown command"):
            render(name, {})
