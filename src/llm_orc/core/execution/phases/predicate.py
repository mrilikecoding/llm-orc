"""Shared predicate evaluation for control-flow primitives.

A tiny grammar over a caller-supplied reference resolver. A predicate is one or
more clauses joined by ` and `; a clause is `${ref}` (truthiness) or
`${ref} == <literal>`. The predicate is true when every clause is true. A
literal is true/false, a number, a quoted string, or one bare word. A quoted
string may contain the word `and`; only an unquoted ` and ` separates clauses.
Anything else (`or`, `&&`, `!=`, a bare word, an empty clause) raises
`PredicateError` naming the predicate and the clause. The guard (`when:`) and
the loop (`until:`) both use it; they differ only in how a `${ref}` resolves.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

Resolver = Callable[[str], Any]


# A quoted string, or the word `and` between spaces. Scanning with both lets a
# quoted literal swallow an `and` inside it, so only a bare ` and ` separates.
_TOKEN = re.compile(r"""("[^"]*"|'[^']*')|\s+and\s+""")
_QUOTED = r"""(?:"[^"]*"|'[^']*')"""
_BARE = r"""[^\s"'=$]+"""
_CLAUSE = re.compile(rf"^(\$\{{[^}}\s]+\}})(?:\s*==\s*({_QUOTED}|{_BARE}))?$")


_SHOWN_LIMIT = 200


class PredicateError(ValueError):
    """A predicate the grammar cannot read."""


def shown(text: str) -> str:
    """``repr`` of ``text`` for a message, cut after 200 characters."""
    if len(text) <= _SHOWN_LIMIT:
        return repr(text)
    cut = len(text) - _SHOWN_LIMIT
    return f"{text[:_SHOWN_LIMIT]!r}... ({cut} more characters)"


def _split_clauses(expr: str) -> list[str]:
    clauses: list[str] = []
    start = 0
    for match in _TOKEN.finditer(expr):
        if match.group(1) is None:
            clauses.append(expr[start : match.start()])
            start = match.end()
    clauses.append(expr[start:])
    return clauses


def _parse(expr: str) -> list[tuple[str, str | None]]:
    """Split into (`${ref}` token, raw literal or None) clauses, or raise."""
    parsed: list[tuple[str, str | None]] = []
    for clause in _split_clauses(expr.strip()):
        match = _CLAUSE.match(clause.strip())
        if match is None:
            raise PredicateError(
                f"invalid predicate {shown(expr)}: clause "
                f"{shown(clause.strip())} is not "
                "'${ref}' or '${ref} == <literal>' (clauses join with ' and ')"
            )
        token = match.group(1)
        if "" in token[2:-1].split("."):
            raise PredicateError(
                f"invalid predicate {shown(expr)}: reference {shown(token)} "
                "has an empty part (each dot-separated part needs a name)"
            )
        parsed.append((token, match.group(2)))
    return parsed


def validate(expr: str) -> None:
    """Raise `PredicateError` unless the grammar can read ``expr``."""
    _parse(expr)


def references(expr: str) -> list[str]:
    """The `${...}` references of ``expr``, braces removed, in clause order."""
    return [token[2:-1] for token, _ in _parse(expr)]


def evaluate(expr: str, resolve: Resolver) -> bool:
    """Evaluate a predicate string against a reference resolver."""
    for token, literal in _parse(expr):
        value = resolve(token)
        if value is token:
            # a resolver that cannot parse a reference hands the text back;
            # as a value that text would be truthy, so a guard would pass
            raise PredicateError(
                f"invalid predicate {shown(expr)}: reference {shown(token)} "
                "cannot be resolved"
            )
        if literal is None:
            holds = bool(value)
        else:
            holds = bool(value == parse_literal(literal))
        if not holds:
            return False
    return True


def parse_literal(token: str) -> Any:
    """Parse a literal: true/false, a number, or a quoted string."""
    if token == "true":
        return True
    if token == "false":
        return False
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {'"', "'"}:
        return token[1:-1]
    try:
        return int(token)
    except ValueError:
        try:
            return float(token)
        except ValueError:
            return token
