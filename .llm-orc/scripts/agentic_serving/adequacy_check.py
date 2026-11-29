#!/usr/bin/env python3
"""Deterministic test-adequacy check — the gate's adequacy signal (#84).

Replaces the model adequacy judge in the gated build round. The 2026-07-09
measurement (benchmarks/judge_adequacy, 3 prompt variants x 128 samples)
showed the model seat never false-accepted garbage tests but false-rejected
25-67% of adequate ones, near-deterministically per fixture — and every
inadequate class has a static signature. The deterministic rule:

    Tests are ADEQUATE when at least one assert is VALUE-BEARING — it
    checks the code's output against an independent expected value.

Value-bearing forms: a comparison bearing on a real call's result whose two
sides are not the same value (directly or via names assigned from the same
call — the tautology channel); a truthy assert that IS a real call
(``assert is_even(4)``) or a name holding one's result; unittest assert
methods over a real call's result; an
exception-expectation try/except around a real call; a mutation-pattern
compare — a name (or subscript of it) checked against an independent
literal/container after that name was passed as an argument to a real
call earlier in the same test body (the spike's turn1_s5 false-reject
class, 2026-07-10: ``add_todo(todos, "x"); assert todos == ["x"]``).
Reflection calls (callable/hasattr/isinstance/type/...) are never
value-bearing.

A call's result reaches an assert through local names (2026-11-29, live:
``loaded = load_todos(path); assert loaded == [...]`` was refused). Within
one test function, in statement order, a name holds a derived value when
its latest assignment's value contains a real call or a derived name
(transitively; tuple unpacking, ``with ... as``, loop targets, walrus,
annotated and augmented assignment), and the test has not written through
a derived name since (a store through an attribute or subscript, a method
called on it outside an assertion, or passing it to a function the test
source defines): a write ends every derivation
made before it, since aliases share the object. A ``with`` body is
straight-line; names bound inside ``if``/``for``/``while``/``try``/
``match`` are not derived after it, and a loop body starts with its own
bindings not derived. A reflection
call or a builtin over constants (``range(3)``) derives nothing through a
name. The tautology channel is the separate, flow-insensitive question
(see ``_Scope``).

Emits the judge seat's contract: {"tests_adequate": bool, "reason": str} —
the accept gate reads it unchanged. Deterministic control per the standing
constraint: model judgment only where a closed check cannot decide.
"""

# /// llm-orc
# files = ["_helpers.py"]
# ///

from __future__ import annotations

import ast
import copy
import json
import sys
from collections.abc import Iterator
from typing import Any, NamedTuple

from _helpers import deps as _deps
from _helpers import payload as _payload
from _helpers import response as _response

# Reflection/introspection calls prove existence, not behavior.
_EXCLUDED_CALLS = {
    "callable",
    "hasattr",
    "isinstance",
    "type",
    "getattr",
    "dir",
    "id",
    "vars",
}


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _real_calls(node: ast.AST) -> list[ast.Call]:
    """Calls that exercise behavior (reflection calls excluded)."""
    return [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and _call_name(n) not in _EXCLUDED_CALLS
    ]


# Two questions are kept apart (review, 2026-11-29):
#
# BEARS ON OUTPUT is flow-sensitive and leans to "no": a name counts only
# while it still holds what a real call returned (Env, below).
#
# SAME VALUE ON BOTH SIDES (the tautology channel) is flow-insensitive and
# leans to "yes": a name may be any value it is assigned anywhere in its
# function, and the old check's whole-unit map of names assigned from a
# call still applies unchanged. Invariant: the new check never judges
# adequate a comparison the old check judged a tautology.

# Whether each local name, at a point in a test function, still holds a
# value that came from a real call. A name absent from the map (a
# parameter, an import, a module global) holds nothing derived.
Env = dict[str, bool]

# Every value a name is assigned anywhere in a test function.
Aliases = dict[str, list[ast.expr]]

# Builtins whose result is fixed by constant arguments: ``range(3)`` or
# ``len([1, 2])`` produce a test-local constant, not a value the code made.
_CONSTANT_BUILTINS = {
    "abs",
    "bool",
    "dict",
    "enumerate",
    "float",
    "frozenset",
    "int",
    "len",
    "list",
    "max",
    "min",
    "range",
    "reversed",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
}

_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)

# Bound on the tautology search: past it, the two sides may be the same.
_MAX_VARIANTS = 64

# Bound on the tautology search across a whole file, in expression nodes
# generated: past it, every remaining comparison counts as not value-bearing.
_FILE_BUDGET = 200_000


class _Budget:
    def __init__(self, nodes: int) -> None:
        self.nodes = nodes

    def spend(self, tree: ast.AST) -> bool:
        """Charge a tree; False once the budget is spent."""
        self.nodes -= sum(1 for _ in ast.walk(tree))
        return self.nodes >= 0


class _Scope(NamedTuple):
    env: Env
    aliases: Aliases
    assigned: dict[str, str]
    budget: _Budget


def _constant_arg(node: ast.expr, env: Env) -> bool:
    if isinstance(node, ast.Call):
        return _constant_call(node, env)
    if isinstance(node, ast.Name):
        return not env.get(node.id, False)
    return _literal_like(node)


def _constant_call(node: ast.Call, env: Env) -> bool:
    return (
        isinstance(node.func, ast.Name)
        and node.func.id in _CONSTANT_BUILTINS
        and all(_constant_arg(arg, env) for arg in node.args)
        and all(_constant_arg(kw.value, env) for kw in node.keywords)
    )


def _store_names(node: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
    }


def _root_name(node: ast.expr) -> str:
    """The name an attribute/subscript/call chain hangs from."""
    while True:
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if not node.args:  # vars(x)[k] = v writes through x
                return ""
            node = node.args[0]
        elif isinstance(node, ast.Call):
            node = node.func
        else:
            return node.id if isinstance(node, ast.Name) else ""


def _is_assertion(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assert):
        return True
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and _call_name(stmt.value).startswith("assert")
    )


def _test_helpers(tree: ast.AST) -> frozenset[str]:
    """Functions the test source defines (any ``def``, at module level,
    nested, or as a test-class method) and lambdas it binds to names: the
    test's own code, not the code under test."""
    names = {
        n.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return frozenset(names)


def _is_helper_call(node: ast.AST, helpers: frozenset[str]) -> bool:
    """A call to a function the test defines: ``helper(...)``, or
    ``self.helper(...)`` / ``cls.helper(...)`` for a test-class method."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in helpers
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in ("self", "cls")
        and func.attr in helpers
    )


def _argument_roots(call: ast.Call) -> set[str]:
    args = (*call.args, *(kw.value for kw in call.keywords))
    return {
        _root_name(arg.value if isinstance(arg, ast.Starred) else arg) for arg in args
    }


def _written_names(node: ast.AST, receivers: bool, helpers: frozenset[str]) -> set[str]:
    """Names the test writes INTO: a store or delete through an attribute
    or subscript of the name, or (with ``receivers``) a method called on
    it, or the name passed to a function the test defines. Each may change
    what the object holds, so it no longer holds only what the call
    returned."""
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Attribute, ast.Subscript)) and isinstance(
            sub.ctx, (ast.Store, ast.Del)
        ):
            names.add(_root_name(sub.value))
        elif _call_name_is(sub, ("setattr", "delattr")):
            assert isinstance(sub, ast.Call)
            names.add(_root_name(sub.args[0]))
        elif receivers and _is_helper_call(sub, helpers):
            assert isinstance(sub, ast.Call)
            names |= _argument_roots(sub)
        elif (
            receivers
            and isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
        ):
            names.add(_root_name(sub.func.value))
    names.discard("")
    return names


def _call_name_is(node: ast.AST, names: tuple[str, ...]) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in names
        and bool(node.args)
    )


def _comprehension_derives(
    node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp, env: Env
) -> bool:
    """Comprehension targets shadow outer names inside it."""
    scope = dict(env)
    for generator in node.generators:
        if _derives(generator.iter, scope):
            return True
        for name in _store_names(generator.target):
            scope[name] = False
        if any(_derives(cond, scope) for cond in generator.ifs):
            return True
    if isinstance(node, ast.DictComp):
        return _derives(node.key, scope) or _derives(node.value, scope)
    return _derives(node.elt, scope)


def _derives(node: ast.AST, env: Env) -> bool:
    """Whether an expression's value comes from a real call: one inside it,
    or a local name that still holds one's result. Reflection calls and
    builtins over constants derive nothing, whatever their arguments."""
    if isinstance(node, ast.Call):
        if _call_name(node) in _EXCLUDED_CALLS:
            return False
        if not _constant_call(node, env):
            return True
    if isinstance(node, ast.Name):
        return env.get(node.id, False)
    if isinstance(node, _COMPREHENSIONS):
        return _comprehension_derives(node, env)
    if isinstance(node, ast.Lambda):
        return False
    return any(_derives(child, env) for child in ast.iter_child_nodes(node))


def _signature(node: ast.AST, assigned: dict[str, str]) -> str:
    """The old check's identity of a compared side: a bare name resolves
    to the call it was assigned from anywhere in the unit (the
    ``expected = f(x); assert f(x) == expected`` tautology channel)."""
    if isinstance(node, ast.Name) and node.id in assigned:
        return assigned[node.id]
    return ast.dump(node)


def _assigned_call_signatures(unit: ast.AST) -> dict[str, str]:
    assigned: dict[str, str] = {}
    for node in ast.walk(unit):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned[target.id] = ast.dump(node.value)
    return assigned


_SEEN = "_adequacy_seen"


def _seen(node: ast.Name) -> frozenset[str]:
    seen: frozenset[str] = getattr(node, _SEEN, frozenset())
    return seen


class _Replace(ast.NodeTransformer):
    def __init__(self, target: ast.AST, replacement: ast.expr) -> None:
        self.target = target
        self.replacement = replacement

    def visit(self, node: ast.AST) -> Any:
        if node is self.target:
            return self.replacement
        return super().visit(node)


def _substituted(tree: ast.expr, name: ast.Name, value: ast.expr) -> ast.expr:
    """A copy of ``tree`` with one occurrence of ``name`` replaced by a copy
    of ``value``; names inside the copy may not take ``name`` again."""
    memo: dict[int, Any] = {}
    copied = copy.deepcopy(tree, memo)
    replacement = copy.deepcopy(value)
    seen = _seen(name) | {name.id}
    for sub in ast.walk(replacement):
        if isinstance(sub, ast.Name):
            setattr(sub, _SEEN, _seen(sub) | seen)
    result: ast.expr = _Replace(memo[id(name)], replacement).visit(copied)
    return result


def _variant_key(tree: ast.expr) -> str:
    seen = [sorted(_seen(n)) for n in ast.walk(tree) if isinstance(n, ast.Name)]
    return ast.dump(tree) + repr(seen)


def _variants(node: ast.expr, aliases: Aliases, budget: _Budget) -> set[str] | None:
    """Every value a compared side may be, by substituting the values its
    names are assigned anywhere in the function; None past either bound."""
    start = copy.deepcopy(node)
    if not budget.spend(start):
        return None
    found = {ast.dump(start)}
    keys = {_variant_key(start)}
    frontier = [start]
    while frontier:
        tree = frontier.pop()
        names = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Load)
            and n.id in aliases
            and n.id not in _seen(n)
        ]
        for name in names:
            for value in aliases[name.id]:
                variant = _substituted(tree, name, value)
                if not budget.spend(variant):
                    return None
                key = _variant_key(variant)
                if key in keys:
                    continue
                if len(keys) >= _MAX_VARIANTS:
                    return None
                keys.add(key)
                found.add(ast.dump(variant))
                frontier.append(variant)
    return found


def _may_be_same(left: ast.expr, right: ast.expr, scope: _Scope) -> bool:
    """Whether the two sides may be one value: the old check's signature
    first (keeps the invariant), then any pair of possible values."""
    if _signature(left, scope.assigned) == _signature(right, scope.assigned):
        return True
    left_values = _variants(left, scope.aliases, scope.budget)
    right_values = _variants(right, scope.aliases, scope.budget)
    if left_values is None or right_values is None:
        return True
    return bool(left_values & right_values)


def _bears_on_output(node: ast.expr, env: Env) -> bool:
    return bool(_real_calls(node)) or _derives(node, env)


def _compare_is_value_bearing(node: ast.Compare, scope: _Scope) -> bool:
    if not _bears_on_output(node, scope.env):
        return False
    if len(node.comparators) == 1:
        return not _may_be_same(node.left, node.comparators[0], scope)
    return True


def _unittest_assert_is_value_bearing(node: ast.Call, scope: _Scope) -> bool:
    name = _call_name(node)
    if not name.startswith("assert"):
        return False
    if name.startswith("assertRaises"):
        return True
    args = node.args
    if len(args) >= 2:
        if not any(_bears_on_output(arg, scope.env) for arg in args[:2]):
            return False
        return not _may_be_same(args[0], args[1], scope)
    if len(args) == 1:
        return _bears_on_output(args[0], scope.env)
    return False


def _pairs(target: ast.expr, value: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    """(name, value) for each local name an assignment target binds."""
    if isinstance(target, ast.Starred):
        target = target.value
    if isinstance(target, ast.Name):
        yield target.id, value
        return
    if not isinstance(target, (ast.Tuple, ast.List)):
        return  # attribute and subscript targets bind no local name
    elts = target.elts
    paired = (
        isinstance(value, (ast.Tuple, ast.List))
        and len(value.elts) == len(elts)
        and not any(isinstance(e, ast.Starred) for e in (*elts, *value.elts))
    )
    for index, elt in enumerate(elts):
        part: ast.expr
        if paired:
            assert isinstance(value, (ast.Tuple, ast.List))
            part = value.elts[index]
        else:
            part = ast.Subscript(value=value, slice=ast.Constant(index), ctx=ast.Load())
        yield from _pairs(elt, part)


def _item(iterable: ast.expr) -> ast.expr:
    return ast.Subscript(value=iterable, slice=ast.Constant("<item>"), ctx=ast.Load())


def _bindings(node: ast.AST) -> Iterator[tuple[str, ast.expr]]:
    """(name, value) for every local binding one node makes."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            yield from _pairs(target, node.value)
    elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
        yield from _pairs(node.target, node.value)
    elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
        current = ast.Name(id=node.target.id, ctx=ast.Load())
        yield node.target.id, ast.BinOp(left=current, op=node.op, right=node.value)
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
        yield from _pairs(node.optional_vars, node.context_expr)
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        yield from _pairs(node.target, _item(node.iter))


def _aliases(func: ast.AST) -> Aliases:
    """Every value each name is assigned in the function, kept only for
    names that may hold a call's result (a value containing a call, or a
    name that may): the others cannot make a side the same call, so the
    tautology search leaves them as they are."""
    aliases: Aliases = {}
    for node in ast.walk(func):
        for name, value in _bindings(node):
            aliases.setdefault(name, []).append(value)
    capable: set[str] = set()
    grew = True
    while grew:
        grew = False
        for name, values in aliases.items():
            if name not in capable and any(
                _real_calls(value)
                or any(
                    isinstance(n, ast.Name) and n.id in capable for n in ast.walk(value)
                )
                for value in values
            ):
                capable.add(name)
                grew = True
    return {name: aliases[name] for name in capable}


def _bind(target: ast.expr, value: ast.expr, env: Env, out: Env) -> None:
    """Bind an assignment target in ``out``, judging each value under the
    env before the statement."""
    for name, part in _pairs(target, value):
        out[name] = _derives(part, env)


def _simple_step(stmt: ast.stmt, env: Env, helpers: frozenset[str]) -> Env:
    """The env after a statement that holds no nested statements: what it
    binds or writes into is killed, then rebound by its assignments and
    walrus targets. An assertion's own method calls kill nothing."""
    receivers = not _is_assertion(stmt)
    out = _killed(env, stmt, helpers, receivers=receivers, compound=False)
    for node in ast.walk(stmt):
        if isinstance(node, ast.NamedExpr):
            _bind(node.target, node.value, env, out)
    for name, value in _bindings(stmt):
        if isinstance(stmt, ast.AugAssign):
            out[name] = env.get(name, False) or _derives(stmt.value, env)
        else:
            out[name] = _derives(value, env)
    return out


def _after_writes(env: Env, written: set[str], reach: set[str]) -> Env:
    """A write goes to an object, and the dataflow tracks names: it cannot
    tell which other names share that object. So a write through a name
    that may hold a call's result ends every derivation made so far; a
    write through any other name ends only that name's."""
    if written & ({name for name, held in env.items() if held} | reach):
        return dict.fromkeys(env, False)
    return {**env, **dict.fromkeys(written, False)}


def _killed(
    env: Env,
    node: ast.AST,
    helpers: frozenset[str],
    receivers: bool = True,
    compound: bool = True,
) -> Env:
    """The env with every name bound or written into anywhere inside
    ``node`` no longer derived. Inside a compound statement a name bound
    there (a loop target, say) may hold a call's result too."""
    stored = _store_names(node)
    written = _written_names(node, receivers, helpers)
    out = _after_writes(env, written, stored if compound else set())
    for name in stored:
        out[name] = False
    for sub in ast.walk(node):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[sub.name] = False
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for alias in sub.names:
                out[(alias.asname or alias.name).split(".")[0]] = False
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            out[sub.name] = False
        elif isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name:
            out[sub.name] = False
        elif isinstance(sub, ast.MatchMapping) and sub.rest:
            out[sub.rest] = False
    return out


class _Flow(NamedTuple):
    envs: dict[int, Env]
    helpers: frozenset[str]


def _flow(body: list[ast.stmt], env: Env, flow: _Flow) -> Env:
    """Walk statements in order, recording the env each one sees."""
    for stmt in body:
        flow.envs[id(stmt)] = env
        env = _step(stmt, env, flow)
    return env


_BRANCHING = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.Try, ast.TryStar, ast.Match)


def _flow_branches(stmt: ast.stmt, env: Env, after: Env, flow: _Flow) -> None:
    """Record the envs inside a branching statement's bodies."""
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        inner = dict(after)
        _bind(stmt.target, _item(stmt.iter), env, inner)
        _flow(stmt.body, inner, flow)
        _flow(stmt.orelse, after, flow)
    elif isinstance(stmt, ast.While):
        _flow(stmt.body, after, flow)
        _flow(stmt.orelse, after, flow)
    elif isinstance(stmt, ast.If):
        _flow(stmt.body, env, flow)
        _flow(stmt.orelse, env, flow)
    elif isinstance(stmt, ast.Try | ast.TryStar):
        _flow(stmt.orelse, _flow(stmt.body, env, flow), flow)
        for handler in stmt.handlers:
            _flow(handler.body, after, flow)
        _flow(stmt.finalbody, after, flow)
    elif isinstance(stmt, ast.Match):
        for case in stmt.cases:
            _flow(case.body, _killed(env, case.pattern, flow.helpers), flow)


def _step(stmt: ast.stmt, env: Env, flow: _Flow) -> Env:
    """The env after one statement. A ``with`` body runs once, straight
    through; every other compound statement kills what it binds or writes
    into, and a loop body starts with those killed (an earlier iteration
    may have rebound them)."""
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        inner = dict(env)
        for item in stmt.items:
            before = dict(inner)
            written = _written_names(item.context_expr, True, flow.helpers)
            inner = _after_writes(inner, written, set())
            if item.optional_vars is not None:
                _bind(item.optional_vars, item.context_expr, before, inner)
        return _flow(stmt.body, inner, flow)
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {**env, stmt.name: False}
    if isinstance(stmt, _BRANCHING):
        after = _killed(env, stmt, flow.helpers)
        _flow_branches(stmt, env, after, flow)
        return after
    return _simple_step(stmt, env, flow.helpers)


def _assertion_scopes(
    unit: ast.AST, budget: _Budget, helpers: frozenset[str]
) -> dict[int, _Scope]:
    """The scope every statement of every function in a test unit sees,
    keyed by statement id. A nested function starts empty: what a closure
    sees depends on when it is called."""
    assigned = _assigned_call_signatures(unit)
    scopes: dict[int, _Scope] = {}
    for node in ast.walk(unit):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            envs: dict[int, Env] = {}
            _flow(node.body, {}, _Flow(envs, helpers))
            aliases = _aliases(node)
            for key, env in envs.items():
                scopes[key] = _Scope(env, aliases, assigned, budget)
    return scopes


def _has_failure_signal(statements: list[ast.stmt]) -> bool:
    """A failure marker inside an expect-raise try body: ``assert False``,
    a bare ``raise``, or ``self.fail()`` — without one, a try/except-pass
    swallows everything and passes any implementation (a wrong-accept
    channel, PR #102 review)."""
    for stmt in statements:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assert):
                test = node.test
                if isinstance(test, ast.Constant) and test.value is False:
                    return True
            elif isinstance(node, ast.Raise):
                return True
            elif isinstance(node, ast.Call) and _call_name(node) == "fail":
                return True
    return False


def _expect_raise_with(node: ast.With | ast.AsyncWith) -> bool:
    """``with self.assertRaises(...):`` / ``with pytest.raises(...):`` — the
    canonical exception-expectation idioms."""
    for item in node.items:
        expr = item.context_expr
        if isinstance(expr, ast.Call):
            name = _call_name(expr)
            if name.startswith("assertRaises") or name == "raises":
                return True
    return False


def _literal_like(node: ast.AST) -> bool:
    """A literal or a container of literals — an independent expected value
    the code cannot have produced."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_literal_like(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        keys_ok = all(k is not None and _literal_like(k) for k in node.keys)
        return keys_ok and all(_literal_like(v) for v in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _literal_like(node.operand)
    return False


def _base_name(node: ast.expr) -> str:
    """The underlying name of a Name or a (nested) subscript of one."""
    while isinstance(node, ast.Subscript):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def _call_arg_names(stmt: ast.stmt, helpers: frozenset[str]) -> set[str]:
    """Bare names passed as arguments to real calls in one statement —
    candidates a ``None``-returning mutator may have mutated. A function
    the test defines is the test's own code, not the code under test, so
    what it does to a name proves nothing."""
    names: set[str] = set()
    for call in _real_calls(stmt):
        if _is_helper_call(call, helpers):
            continue
        for arg in (*call.args, *(kw.value for kw in call.keywords)):
            if isinstance(arg, ast.Name):
                names.add(arg.id)
    return names


def _mutation_compare(node: ast.Compare, mutated: set[str]) -> bool:
    """A call-free compare of a mutated name (or subscript of it) against
    an independent literal/container — the mutation-test pattern."""
    if _real_calls(node) or len(node.comparators) != 1:
        return False
    left, right = node.left, node.comparators[0]
    return any(
        _base_name(side) in mutated and _literal_like(other)
        for side, other in ((left, right), (right, left))
    )


def _ordered_statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Statements in source order, recursing into compound bodies."""
    for stmt in body:
        yield stmt
        for handler in getattr(stmt, "handlers", []):
            yield from _ordered_statements(handler.body)
        for field in ("body", "orelse", "finalbody"):
            nested = getattr(stmt, field, None)
            if nested:
                yield from _ordered_statements(nested)


def _mutation_asserts(unit: ast.AST, helpers: frozenset[str]) -> int:
    """Mutation-pattern asserts in a test unit: the compared name was passed
    to a real call EARLIER in the same test body, then checked against a
    literal/container (spike 2026-07-10, turn1_s5 false-reject class —
    ``add_todo(todos, "x"); assert todos == ["x"]``). This rule requires
    the compare be call-free; when the mutated name also holds a derived
    value, the compare rule counts the same assert too (only the count in
    the reason changes)."""
    count = 0
    funcs = [
        n
        for n in ast.walk(unit)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for func in funcs:
        mutated: set[str] = set()
        for stmt in _ordered_statements(func.body):
            if (
                isinstance(stmt, ast.Assert)
                and isinstance(stmt.test, ast.Compare)
                and _mutation_compare(stmt.test, mutated)
            ):
                count += 1
            mutated |= _call_arg_names(stmt, helpers)
    return count


def _assert_is_value_bearing(node: ast.Assert, scope: _Scope) -> bool:
    test = node.test
    if isinstance(test, ast.Compare):
        return _compare_is_value_bearing(test, scope)
    if isinstance(test, ast.Name):
        return scope.env.get(test.id, False)  # as a truthy assert on the call
    return isinstance(test, ast.Call) and _call_name(test) not in _EXCLUDED_CALLS


def _try_is_value_bearing(node: ast.Try) -> bool:
    specific = any(handler.type is not None for handler in node.handlers)
    return (
        specific
        and any(_real_calls(stmt) for stmt in node.body)
        and _has_failure_signal(node.body)
    )


def _node_is_value_bearing(node: ast.AST, scope: _Scope) -> bool:
    if isinstance(node, ast.Assert):
        return _assert_is_value_bearing(node, scope)
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return _unittest_assert_is_value_bearing(node.value, scope)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return _expect_raise_with(node) and any(_real_calls(stmt) for stmt in node.body)
    if isinstance(node, ast.Try):
        return _try_is_value_bearing(node)
    return False


def _value_bearing_asserts(
    unit: ast.AST, budget: _Budget, helpers: frozenset[str]
) -> int:
    """Value-bearing asserts within one test unit (function or class)."""
    scopes = _assertion_scopes(unit, budget, helpers)
    outside = _Scope({}, {}, _assigned_call_signatures(unit), budget)
    count = sum(
        1
        for node in ast.walk(unit)
        if _node_is_value_bearing(node, scopes.get(id(node), outside))
    )
    return count + _mutation_asserts(unit, helpers)


def _is_test_class(node: ast.ClassDef) -> bool:
    """Match the runner's dialect: Test*-named classes OR any
    unittest.TestCase subclass regardless of name."""
    if node.name.startswith("Test"):
        return True
    for base in node.bases:
        base_name = base.attr if isinstance(base, ast.Attribute) else ""
        if isinstance(base, ast.Name):
            base_name = base.id
        if "TestCase" in base_name:
            return True
    return False


def _test_units(tree: ast.Module) -> list[ast.AST]:
    units: list[ast.AST] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                units.append(node)
        elif isinstance(node, ast.ClassDef) and _is_test_class(node):
            units.append(node)
    return units


def check_tests(tests: str) -> dict[str, Any]:
    try:
        tree = ast.parse(tests)
    except SyntaxError as error:
        return {
            "tests_adequate": False,
            "reason": f"tests do not parse: {error.msg}",
        }
    units = _test_units(tree)
    if not units:
        return {
            "tests_adequate": False,
            "reason": "no test functions or TestCase classes found",
        }
    budget = _Budget(_FILE_BUDGET)
    helpers = _test_helpers(tree)
    total = sum(_value_bearing_asserts(unit, budget, helpers) for unit in units)
    if total == 0:
        return {
            "tests_adequate": False,
            "reason": (
                "no value-bearing asserts: the tests never check the code's "
                "output against an expected value"
            ),
        }
    return {
        "tests_adequate": True,
        "reason": f"{total} value-bearing assert(s) check real outputs",
    }


def _contract(payload: dict[str, Any]) -> dict[str, Any]:
    """The executor's echoed {requirement, code, tests} from the dependency
    envelope (flat direct payload as fallback, mirroring the executor)."""
    for dep in _deps(payload).values():
        try:
            parsed = json.loads(_response(dep))
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict) and "tests" in parsed:
            return parsed
    return payload


def main() -> None:
    payload = _payload(sys.stdin.read().strip())
    contract = _contract(payload)
    print(json.dumps(check_tests(str(contract.get("tests", "")))))


if __name__ == "__main__":
    main()
