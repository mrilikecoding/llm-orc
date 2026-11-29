# Adequacy: a call's result reaches an assert through a name (#84)

## Defect

On 2026-11-29, in a live run through a real client, the turn "create
storage.py with save_todos and load_todos functions using json" was refused
in all three runs, both rounds each, as "tests inadequate to verify the
requirement" ("no value-bearing asserts"), on tests such as
`loaded = load_todos(path)` then `assert loaded == ["Buy milk", "Walk dog"]`.
`_compare_is_value_bearing` required a call inside the compared expression;
a name assigned from a call one line earlier did not count. Since the module
map this turn had passed 14 of 27 live runs, and the next turn fell with it.

## Corpus

Every gated round recorded under `/Users/Shared/llm-orc-runs/`
(`2026-11-28-main-records-ladder`, `2026-11-28-edit-gate-live`,
`2026-11-29-edit-gate-live-2` to `-4`, serves 1 to 3 and the probe): 159
rounds, 134 judged adequate, 25 inadequate (an earlier count of 158 merged
two rounds of one record with identical tests). Below, "main" is the first,
"live-1" the second, "live-2" to "live-4" the rest; s1 to s3 are serves.

| Turn | Rounds refused | Class | Assertion shape |
|---|---|---|---|
| create storage.py (live-1 s3, live-2 s1 s3, live-3 s1 s3, live-4 s1 s2 s3) | 16 | false | name from `load_todos(...)` == literal or constant name; file read back with `json.load`/`f.read()` after the save == literal |
| update todo.py to persist todos (live-1 s2, live-3 s2) | 2 | false | the same two shapes |
| priority probe (main probe, live-1 probe, live-4 probe x2) | 4 | false | `todo = store.add(...)`, `todo["priority"] == "high"`; `todos = store.list()`, `todos[0][...] == literal`; `"low" in result.stdout` |
| done-command probe (live-1 probe) | 1 | false | `todo = store.list()`, `todo[0]["done"] is True` |
| ruff probe (live-3 probe, round 1) | 1 | external tool | `result = subprocess.run(["ruff", ...])`, `result.returncode == 0` |
| ruff probe (live-3 probe, round 2) | 1 | true | only `assert False` in an `except` handler |

23 of 25 refusals were false; the new rule accepts all 23. Ruff round 1
also moves to adequate, the verdict the direct form
`assert subprocess.run([...]).returncode == 0` already gets; its tests
failed, so the gate refused it on that term either way. The true refusal
stays refused; none of the 134 adequate rounds changes. Representative
texts: `tests/fixtures/serving_recorded/adequacy/`, and a sample of 14
adequate rounds (one per recorded turn, plus `pytest.raises` and
`subprocess` shapes) in its `adequate/` folder, pinned adequate.

## Rule

Two questions are kept apart. Bearing on output is flow-sensitive and leans
to "no"; same value on both sides (the tautology channel) is
flow-insensitive and leans to "yes". Invariant, in the code and pinned
against the old check loaded from git: the new check never judges adequate
a comparison the old check judged a tautology.

Bearing: an assertion bears on the code's output when what it compares
contains a real call (as before) or a local name still holding a call's
result. Within one test function, in statement order, a name holds one when
its latest assignment's value contains a real call or such a name,
transitively, and the test has not written through a derived name since.
A write is a store or delete through an attribute or subscript (or
`vars(x)[k]`, `setattr`, `delattr`), an augmented store there, a method
called on the name outside an assertion, or the name (or a chain rooted at
it) passed to a function the test source defines: any `def` in the file,
nested or a test-class method called as `self.helper(x)`, or a lambda bound
to a name. That is the test's own code. A helper's result still counts as a
call's result (`store = make_store(tmp_path)` is derived); calls to
anything the file does not define (the code under test, imports, builtins)
are not writes. A write goes to an object while
the dataflow tracks names, and an alias of a derived name is itself derived
(assignment, containers, loop targets, unpacking, `with`, comprehensions),
so a write through any derived name ends every derivation made before it;
names assigned from a call after it are derived as usual. A write through a
name that is not derived (`log = []; log.append(1)`) ends nothing.
Covered: plain, annotated and augmented
assignment, tuple and list unpacking, `with ... as`, `for` targets, walrus,
comprehensions. A bare `assert name` counts like `assert f(x)`;
`assert not name` does not. The unittest branch uses the same rule. The
#111 mutation rule is unchanged and independent: a name passed as an
argument and then stored through by the test still counts through it.
#111 now skips calls to functions the test defines: what the test's own
helper does to a name proves nothing about the code. This refuses
`def mark(t): t["done"] = True; mark(todo); assert todo["done"] is True`,
which the old check accepted through #111; no labelled fixture and no
recorded round calls a test-defined helper with an argument.

Conservative: a `with` body is straight-line; names bound inside `if`,
`for`, `while`, `try` or `match` are not derived after it, and a loop body
starts with its own bindings not derived. A reflection call or a builtin
over constants (`range(3)`) derives nothing through a name. Nested
functions start empty; helpers are not followed.

Tautology: the old whole-unit map of names assigned from a call applies
unchanged, then each side's possible values (substituting every value a
name is assigned anywhere in its function, each name once per chain) are
compared; past 64 variants the sides count as the same. Only names that may
hold a call's result take part in the search. Across a file the search
spends at most 200,000 expression nodes; past that, remaining comparisons
count as not value-bearing. Bearing is a per-name flag, so no expression
grows.

## Labelled corpus (`benchmarks/judge_adequacy/fixtures.yaml`)

| | Accept | False refuse | Refuse | False accept |
|---|---|---|---|---|
| Before | 9 | 0 | 7 | 0 |
| After | 9 | 0 | 7 | 0 |

Open. False refusals that predate this change: a `match` capture,
`try/except/else: assert False`, fixture parameters, `self.x` set in
`setUp`, module-level names, helper assertions,
`store.add("a"); assert store.items == [...]`. Also still refused, as
under the old check, though earlier builds of this change accepted it:
`first = items[0]; items.append("z"); assert first == "a"` (the write
rule). False refusals this change adds where the old check accepted:
`x = f(1); x = g(2); assert f(1) == x` (a name's values are taken from every
assignment); a name with more than 64 possible call-valued values; a file
past the work budget; a real call to the code under test whose name a
class in the test file also defines as a method (`class FakeStore` with
`def add_todo`, then `add_todo(todos, "x")`: every `def` in the test file
is taken for a helper). The check cannot tell the code under test from
another callee (ruff round 1). A helper that only reads
(`def check(t): assert t.done is False`, then `check(todo)`) still ends
derivation, so a later assert on `todo` is refused; helper-only suites
were not followed before either.

Review record: the first build (8e27ea66, 2f67d71f) was blocked on a write
through a derived name being accepted (F1) and the tautology channel losing
names bound under control flow (F2), with unbounded resolution (F3) and two
unpinned mutants (literal unpacking, augmented assignment); fixed in
6c996a67. The second review (006fb248) was blocked on a write through one
name leaving its aliases derived; fixed by ending every derivation at a
write through a derived name, with the call-capable narrowing of the search
and the per-file budget, in 523bbd84 and c99bd7fa. The lead review of
c99bd7fa accepted it with one accept closed: passing a derived name to a
helper the test defines is a write by the test, and #111 skips such
helpers; fixed in the commit that follows.

A third independent review, of `9e46dd3e`: approved, no blocker; the
tautology invariant and every fixture hold. It listed wrong accepts that
remain, each rated low in plausibility for a small model's tests of a small
function, and none accepted by the old check:
- A method call inside an assignment (`todo = store.add("a")`) clears the
  receiver's own flag, so a later write through that receiver
  (`store.todos[0]["done"] = True`) is taken for a write through a
  test-local name and does not end `todo`'s derivation.
- Writes the rule does not see: through an alias bound inside an `if` or
  `try` and used after it, or a loop target used after its loop; through
  `self.x`, a class attribute or `globals()`; inside a nested function that
  closes over the name; inside a comprehension or lambda through its
  target; a mutating call inside an assertion the old check did not count;
  a test-defined helper whose name starts with `assert_`; `monkeypatch.setattr`,
  `patch.object`, `object.__setattr__`; a helper reached through
  `functools.partial`, another name, `map`, an inline instance or a
  staticmethod; a helper imported from another test module.
- The result of a helper the test defines counts as a call's result, as it
  did in a direct comparison under the old check; tests written through a
  name reach that leniency more often.
It also found the capability fixpoint over aliases is quadratic and
outside the work budget (38.6 s for a 5,000-name reverse alias chain in
one function, a contrived input), one behaviour with no pin (a method call
inside an assignment value is a write; pinned since), and the sentence
about new false refusals corrected above.

## Live result (2026-11-29, `live/final-head/`)

Exit check through real OpenCode 1.18.31 on `9e46dd3e` (the code as
merged, before the last test and note commit), local seats, one serve
start per battery, three ladder runs and the probe, scored from the truth
files by an agent that neither wrote the change nor ran it, with shipped
files exercised. An earlier check on the first build (`2f67d71f`) is
under `/Users/Shared/llm-orc-runs/2026-11-29-adequacy-live`; not scored.

| | v0.26.0 (`a1a3d582`) | This change |
|---|---|---|
| Ladder (of 13, turn 10 read leniently) | 11, 10, 11 | 11, 11, 12 |
| Turn 6 (`storage.py`) | 0 of 3, refused "tests inadequate" | 3 of 3, each file exercised |
| Rounds refused as "tests inadequate" | 6 on turn 6 alone | 0 of 36 gated rounds |
| Probe (of 7) | 3: turns 1, 4, 7 | 3: turns 1, 4, 7 |
| Reply contradicting the workspace | 0 | 0 |

The scorer read the tests of all 36 gated rounds. No round was judged
inadequate. Of the rounds judged adequate, three on turn 7 had tests that
never call the delivered `todo.py` (they save and load through `storage`
themselves); each was refused by the participation controls (twice "the
tests never exercise the deliverable", once "the tests pass on todo.py as
it was before this change"), so none shipped. The adequacy check answers
"do the tests check some call's output"; "is it the delivered code" is the
participation controls' question, and the two caught every such round
here.

Turn 7 now gets a build in every run, since `storage.py` exists, and was
refused in all three: the tests did not pass twice, the participation
control once. Nothing was written. It is the next miss on the ladder.

One file shipped broken, on ladder 1 turn 4 ("write tests for todo.py"),
and not through this change: turn 1 had written `todo.py` with a
module-level `todos` list, and the five generated tests each pass alone
and two fail together, because they share that list. The gate runs each
test in its own process and passed them; pytest runs them in one. The old
adequacy check gives the same verdict on those tests (run on the recorded
round: adequate, six value-bearing asserts, both versions). The reply
"Wrote test_todo.py." claims no green run. This is the gate's runner not
being pytest, on #84.

Other misses: ladder 2 turn 2, refused because the candidate dropped
`add_todo`; probe turns 3, 5 and 6 as before; probe turn 2 refused as
designed, with `remove()` on disk from turn 1.
