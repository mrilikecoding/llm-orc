"""Predicates are checked when an ensemble loads, before anything runs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_orc.core.config.ensemble_config import EnsembleLoader

REPO_ENSEMBLES = Path(__file__).parents[4] / ".llm-orc" / "ensembles"

MALFORMED = [
    "${a.ok} or ${b.ok}",
    "${a.ok} && ${b.ok}",
    "${a.ok} and",
    "ready",
    "${a.ok} != 1",
    "${a.ok} extra",
    "",
]


def _load(tmp_path: Path, agents: list[dict[str, Any]]) -> Any:
    path = tmp_path / "e.yaml"
    path.write_text(
        yaml.dump({"name": "e", "description": "d", "agents": agents}),
    )
    return EnsembleLoader().load_from_file(str(path))


def _guarded(when: str) -> list[dict[str, Any]]:
    return [
        {"name": "a", "script": "echo '{}'"},
        {"name": "b", "script": "echo '{}'"},
        {"name": "n", "script": "echo n", "depends_on": ["a", "b"], "when": when},
    ]


def _looped(until: str) -> list[dict[str, Any]]:
    loop = {"body": "body", "until": until, "max_iterations": 2}
    return [{"name": "l", "loop": loop}]


class TestMalformedWhen:
    @pytest.mark.parametrize("when", MALFORMED)
    def test_refused_at_load_naming_the_predicate(
        self, tmp_path: Path, when: str
    ) -> None:
        message = re.escape(f"invalid predicate {when!r}")
        with pytest.raises(ValueError, match=message):
            _load(tmp_path, _guarded(when))


class TestMalformedUntil:
    @pytest.mark.parametrize("until", MALFORMED)
    def test_refused_at_load_naming_the_predicate(
        self, tmp_path: Path, until: str
    ) -> None:
        message = re.escape(f"invalid predicate {until!r}")
        with pytest.raises(ValueError, match=message):
            _load(tmp_path, _looped(until))


class TestLongPredicate:
    def test_refusal_message_is_bounded(self, tmp_path: Path) -> None:
        when = "${a.ok} or " + "x" * 3000
        with pytest.raises(ValueError, match="more characters") as raised:
            _load(tmp_path, _guarded(when))
        assert len(str(raised.value)) < 1000


class TestWellFormed:
    def test_and_predicates_load(self, tmp_path: Path) -> None:
        _load(tmp_path, _guarded("${a.ok} and ${b.ok} == 3"))
        _load(tmp_path, _looped("${x.done} and ${x.count} == 3"))


class TestReferencedNodes:
    def test_unknown_node_name_refused_at_load(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"Agent 'n'.*node 'nope'"):
            _load(tmp_path, _guarded("${a.ok} and ${nope.ok}"))

    def test_reference_without_a_field_refused_at_load(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"\$\{a\}"):
            _load(tmp_path, _guarded("${a}"))

    def test_input_is_not_an_unknown_node(self, tmp_path: Path) -> None:
        _load(tmp_path, _guarded("${input.flag}"))


EMPTY_PART_REFS = ["${c.}", "${.ok}", "${a..b}", "${input.}", "${c.} and ${a.ok}"]


class TestEmptyReferenceParts:
    @pytest.mark.parametrize("when", EMPTY_PART_REFS)
    def test_when_refused_at_load_naming_the_empty_part(
        self, tmp_path: Path, when: str
    ) -> None:
        agents = _guarded(when)
        agents.insert(1, {"name": "c", "script": "echo '{}'"})
        with pytest.raises(ValueError, match=r"Agent 'n'.*empty part"):
            _load(tmp_path, agents)

    @pytest.mark.parametrize("until", ["${ok.}", "${.ok}", "${a..b}"])
    def test_until_refused_at_load_naming_the_empty_part(
        self, tmp_path: Path, until: str
    ) -> None:
        with pytest.raises(ValueError, match=r"Agent 'l'.*empty part"):
            _load(tmp_path, _looped(until))


def _fan_out_ensemble(when: str, scan: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"name": "lister", "script": "echo '[1, 2]'"},
        {"name": "scan", "script": "echo '{}'", "depends_on": ["lister"], **scan},
        {"name": "n", "script": "echo n", "depends_on": ["scan"], "when": when},
    ]


class TestFanOutInstances:
    def test_instance_of_a_fan_out_node_loads(self, tmp_path: Path) -> None:
        _load(tmp_path, _fan_out_ensemble("${scan[0].ok}", {"fan_out": True}))

    def test_instance_of_a_node_that_is_not_fan_out_is_refused(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match=r"Agent 'n'.*'scan\[0\]'.*fan_out"):
            _load(tmp_path, _fan_out_ensemble("${scan[0].ok}", {}))

    def test_instance_of_an_unknown_node_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"names no node 'nope'"):
            _load(tmp_path, _fan_out_ensemble("${nope[0].ok}", {"fan_out": True}))


def _node(name: str, *deps: str, when: str | None = None) -> dict[str, Any]:
    node: dict[str, Any] = {"name": name, "script": "echo '{}'"}
    if deps:
        node["depends_on"] = list(deps)
    if when is not None:
        node["when"] = when
    return node


class TestWhenReadsAnEarlierPhase:
    def test_node_that_is_not_a_dependency_but_runs_earlier_is_accepted(
        self, tmp_path: Path
    ) -> None:
        # z has no dependencies (phase 0); n runs in phase 3
        agents = [
            _node("g"),
            _node("x", "g"),
            _node("y", "x"),
            _node("z"),
            _node("n", "y", when="${z.ok}"),
        ]
        _load(tmp_path, agents)

    def test_sibling_in_an_earlier_phase_is_accepted(self, tmp_path: Path) -> None:
        # a and b share phase 0; n runs in phase 1
        agents = [_node("a"), _node("b"), _node("n", "a", when="${b.ok}")]
        _load(tmp_path, agents)


class TestWhenNeedsAnEarlierPhase:
    def test_node_in_the_same_phase_is_refused(self, tmp_path: Path) -> None:
        agents = _guarded("${a.ok}")
        agents.append({"name": "z", "script": "echo z", "when": "${a.ok}"})
        with pytest.raises(
            ValueError,
            match=r"Agent 'z'.*'a'.*not have run yet.*same phase or later.*depends_on",
        ):
            _load(tmp_path, agents)

    def test_node_in_a_later_phase_is_refused(self, tmp_path: Path) -> None:
        agents = [_node("a"), _node("b", "a"), _node("n", when="${b.ok}")]
        with pytest.raises(ValueError, match=r"Agent 'n'.*'b'.*not have run yet"):
            _load(tmp_path, agents)

    def test_transitive_dependency_is_accepted(self, tmp_path: Path) -> None:
        agents = _guarded("${a.ok}")
        agents.append(
            {"name": "z", "script": "echo z", "depends_on": ["n"], "when": "${a.ok}"}
        )
        _load(tmp_path, agents)

    def test_dict_form_dependency_is_accepted(self, tmp_path: Path) -> None:
        agents = _guarded("${a.ok}")
        agents[2]["depends_on"] = [{"agent_name": "a"}]
        _load(tmp_path, agents)

    def test_fan_out_instance_needs_its_node_as_a_dependency(
        self, tmp_path: Path
    ) -> None:
        agents = _fan_out_ensemble("${scan[0].ok}", {"fan_out": True})
        agents[2]["depends_on"] = ["lister"]
        with pytest.raises(ValueError, match=r"Agent 'n'.*'scan'.*not have run yet"):
            _load(tmp_path, agents)

    def test_input_needs_no_dependency_when_no_node_is_named_input(
        self, tmp_path: Path
    ) -> None:
        agents = [{"name": "z", "script": "echo z", "when": "${input.flag}"}]
        _load(tmp_path, agents)

    def test_a_node_named_input_must_be_a_dependency(self, tmp_path: Path) -> None:
        agents: list[dict[str, Any]] = [
            {"name": "input", "script": "echo '{}'"},
            {"name": "z", "script": "echo z", "when": "${input.flag}"},
        ]
        with pytest.raises(ValueError, match=r"Agent 'z'.*'input'.*shadows"):
            _load(tmp_path, agents)
        agents[1]["depends_on"] = ["input"]
        _load(tmp_path, agents)


class TestRepoEnsembles:
    def test_every_repo_ensemble_still_loads(self) -> None:
        paths = sorted(REPO_ENSEMBLES.rglob("*.yaml"))
        assert paths
        for path in paths:
            EnsembleLoader().load_from_file(str(path))
