"""Tests for the shared predicate grammar."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from llm_orc.core.execution.phases import predicate


def _resolver(values: dict[str, Any]) -> Callable[[str], Any]:
    return lambda token: values[token]


class TestTruthiness:
    def test_truthy_reference_is_true(self) -> None:
        assert predicate.evaluate("${ok}", _resolver({"${ok}": True})) is True

    def test_falsy_reference_is_false(self) -> None:
        assert predicate.evaluate("${ok}", _resolver({"${ok}": False})) is False


class TestEquality:
    def test_string_equality(self) -> None:
        resolve = _resolver({"${choice}": "code"})
        assert predicate.evaluate('${choice} == "code"', resolve) is True
        assert predicate.evaluate('${choice} == "prose"', resolve) is False

    def test_bool_literals(self) -> None:
        assert predicate.evaluate("${ok} == true", _resolver({"${ok}": True})) is True
        assert predicate.evaluate("${ok} == false", _resolver({"${ok}": False})) is True

    def test_int_literal(self) -> None:
        assert predicate.evaluate("${n} == 5", _resolver({"${n}": 5})) is True

    def test_float_literal(self) -> None:
        assert predicate.evaluate("${x} == 1.5", _resolver({"${x}": 1.5})) is True


class TestUnquotedStringFallback:
    def test_unparseable_literal_compares_as_string(self) -> None:
        resolve = _resolver({"${s}": "open"})
        assert predicate.evaluate("${s} == open", resolve) is True


class TestAnd:
    def test_true_only_when_every_clause_is_true(self) -> None:
        expr = "${a} and ${b}"
        for a, b, want in [
            (True, True, True),
            (True, False, False),
            (False, True, False),
            (False, False, False),
        ]:
            resolve = _resolver({"${a}": a, "${b}": b})
            assert predicate.evaluate(expr, resolve) is want

    def test_clauses_may_mix_truthiness_and_equality(self) -> None:
        expr = "${x.done} and ${x.count} == 3"
        values = {"${x.done}": True, "${x.count}": 3}
        assert predicate.evaluate(expr, _resolver(values)) is True
        values["${x.count}"] = 2
        assert predicate.evaluate(expr, _resolver(values)) is False

    def test_three_clauses(self) -> None:
        resolve = _resolver({"${a}": True, "${b}": True, "${c}": False})
        assert predicate.evaluate("${a} and ${b} and ${c}", resolve) is False

    def test_and_inside_a_quoted_literal_is_not_a_separator(self) -> None:
        resolve = _resolver({"${a.name}": "salt and pepper", "${b}": True})
        expr = '${a.name} == "salt and pepper"'
        assert predicate.evaluate(expr, resolve) is True
        assert predicate.evaluate(expr + " and ${b}", resolve) is True
        single = "${a.name} == 'salt and pepper' and ${b}"
        assert predicate.evaluate(single, resolve) is True


MALFORMED = [
    "${a} or ${b}",
    "${a} && ${b}",
    "${a} and",
    "${a} and and ${b}",
    "and ${a}",
    "${a} AND ${b}",
    "${a} != 1",
    "${a} >= 1",
    "${a} == ",
    "${a} == ${b}",
    "ready",
    "${a} extra",
    "",
    "   ",
    '${a} == "unterminated',
]


class TestMalformed:
    @pytest.mark.parametrize("expr", MALFORMED)
    def test_evaluate_raises_instead_of_passing(self, expr: str) -> None:
        with pytest.raises(predicate.PredicateError):
            predicate.evaluate(expr, lambda token: True)

    def test_message_names_the_predicate_and_the_clause(self) -> None:
        with pytest.raises(predicate.PredicateError) as raised:
            predicate.evaluate("${a} and ready", lambda token: True)
        assert "'${a} and ready'" in str(raised.value)
        assert "'ready'" in str(raised.value)

    def test_validate_raises_without_a_resolver(self) -> None:
        with pytest.raises(predicate.PredicateError):
            predicate.validate("${a} or ${b}")
        predicate.validate("${a} and ${b} == 2")

    def test_references_lists_each_ref_without_the_braces(self) -> None:
        refs = predicate.references('${a.x} and ${b.y} == "q and r"')
        assert refs == ["a.x", "b.y"]


class TestEmptyReferenceParts:
    @pytest.mark.parametrize("ref", ["${c.}", "${.ok}", "${a..b}", "${input.}"])
    def test_evaluate_raises_naming_the_empty_part(self, ref: str) -> None:
        with pytest.raises(predicate.PredicateError, match="empty part"):
            predicate.evaluate(f"{ref} and ${{x.y}}", lambda token: True)


class TestUnresolvedReference:
    def test_a_resolver_handing_back_the_token_raises(self) -> None:
        with pytest.raises(predicate.PredicateError, match=r"\$\{ok\}"):
            predicate.evaluate("${ok}", lambda token: token)

    def test_a_resolver_handing_back_the_token_raises_in_equality(self) -> None:
        with pytest.raises(predicate.PredicateError, match=r"\$\{ok\}"):
            predicate.evaluate("${ok} == '${ok}'", lambda token: token)

    def test_a_resolved_none_is_false_not_an_error(self) -> None:
        assert predicate.evaluate("${ok}", lambda token: None) is False


class TestLongPredicateInMessage:
    def test_a_long_predicate_is_cut_with_a_marker(self) -> None:
        expr = "${a} or " + "x" * 3000
        with pytest.raises(predicate.PredicateError) as raised:
            predicate.validate(expr)
        message = str(raised.value)
        assert len(message) < 800
        assert "more characters" in message
        assert "${a} or " in message

    def test_a_short_predicate_is_shown_whole_with_repr_escaping(self) -> None:
        with pytest.raises(predicate.PredicateError) as raised:
            predicate.validate("${a}\nor ready")
        assert "'${a}\\nor ready'" in str(raised.value)
        assert "more characters" not in str(raised.value)
