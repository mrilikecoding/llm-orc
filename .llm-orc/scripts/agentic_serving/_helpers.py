#!/usr/bin/env python3
"""Shared helpers for the agentic_serving script nodes (issue #92).

Python sets ``sys.path[0]`` to the script's directory, so sibling scripts
import this module directly. One implementation each for the three things
every node re-implemented: the script-node payload contract, the
sub-ensemble envelope peel, and fenced-code extraction — the extractors had
drifted into three divergent copies, so the accept gate could judge
different code than emit shipped.
"""

from __future__ import annotations

import ast
import json
import posixpath
import re
from typing import Any, NamedTuple

# Fences tagged with a shell-ish language are usage examples, not code.
SHELL_LANGS = {"bash", "sh", "shell", "console", "zsh", "text"}

# The TDD retry sentinel (issue #100): a rejected round whose tests collected
# and were judged adequate carries them under this marker; route dispatches
# the held round on it, and gather reads the tests back out. One constant —
# the envelope writes it, route and gather read it.
HELD_TESTS_MARKER = "[HELD TESTS: round 1 spec; regenerate ONLY the code]"

# The note existing_spec writes ahead of the marker when the held tests are
# the workspace's own (#182): gather reads it back so the gate does not
# present user-written tests as "adequacy carried from round 1".
EXISTING_TESTS_NOTE = "[The workspace's own tests fail on the current code: "

# A serve marker counts only as a whole column-0 line (#84 review B2), and no
# text the serve did not write sits at column 0 of a round input (second
# review B-B): the rendering's lines carry a role prefix or an indent, and
# every other foreign text (the user's ask, the held tests, an executor
# report, an accept reason, the prior code of a re-fix) is embedded through
# ``embed_ask``, ``embed_lines`` or ``embed_block``. Embedding splits on
# ``\n`` only and prefixes every later line, empty ones included, with
# ``_EMBED``, and its readers remove exactly that prefix, so the text comes
# back byte for byte. Every reader that looks for a column-0 line splits on
# ``\n`` only too: ``splitlines`` would also break at a form feed, a bare
# carriage return or U+2028 inside embedded text and see a forged line.
_HELD_LINE_RE = re.compile(
    r"^" + re.escape(HELD_TESTS_MARKER) + r"[ \t]*$", re.MULTILINE
)
_EMBED = "  "


def column_lines(text: str) -> list[str]:
    """``text``'s lines for a reader that looks for column-0 lines: split
    on ``\n`` only, so a form feed, a bare carriage return or U+2028 inside
    a line is not a line break; a final newline ends the last line, as it
    does for ``splitlines``."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def embed_lines(text: str) -> str:
    """``text`` for inline use in a serve-authored line: every line after
    the first is indented two spaces, so none starts at column 0."""
    return text.replace("\n", "\n" + _EMBED)


def embed_ask(ask: str) -> str:
    """The user's ask as it follows the request marker: its first line on
    the marker's line, every later line two spaces in (``split_request``
    recovers it)."""
    return embed_lines(ask)


def embed_block(text: str) -> str:
    """``text`` as an indented block: every line, empty and whitespace-only
    ones included, indented two spaces (``unembed_block`` inverts it)."""
    return "\n".join(_EMBED + line for line in text.split("\n"))


def unembed_block(text: str) -> str:
    """The text ``embed_block`` embedded: the prefix removed from each
    line (a line without it is kept as it is)."""
    return "\n".join(line.removeprefix(_EMBED) for line in text.split("\n"))


class HeldSplit(NamedTuple):
    """A round input cut at the serve's HELD marker line: the text before
    it, the text after it, and whether the serve note right before it is
    the existing-tests note."""

    before: str
    after: str
    existing_tests: bool


def _last_column_zero_line(text: str) -> str:
    for line in reversed(text.split("\n")):
        if line.strip() and not line[0].isspace():
            return line
    return ""


def held_split(text: str) -> HeldSplit | None:
    """``text`` cut at the LAST column-0 HELD marker line after the ask, or
    None when it has none. Only the serve writes there: a held round's tests
    follow the marker, and the existing-tests note counts only as the last
    column-0 line before it, which is where ``existing_spec`` writes it."""
    start = len(text) - len(split_request(text).after)
    marks = list(_HELD_LINE_RE.finditer(text, start))
    if not marks:
        return None
    before, after = text[: marks[-1].start()], text[marks[-1].end() :]
    note = _last_column_zero_line(before[start:])
    return HeldSplit(before, after, note.startswith(EXISTING_TESTS_NOTE))


def held_tests(after: str) -> str | None:
    """The fenced tests right after a HELD marker line, exactly as they were
    embedded, or None when no fence opens there. The fence closes at the
    first column-0 fence line, which embedded text cannot produce."""
    lines = after.split("\n")
    index = 0
    while index < len(lines) and not lines[index].strip():
        index += 1
    if index == len(lines) or not lines[index].startswith("```"):
        return None
    body: list[str] = []
    for line in lines[index + 1 :]:
        if line.startswith("```"):
            break
        body.append(line)
    return unembed_block("\n".join(body))


# The convergent-fix sentinel (rung 2, docs/plans/2026-07-12-convergent-fix-
# design.md): classify composes the fix-led write's content under this
# marker in the re-fix dispatch_input; refix_gather reads it back out. One
# constant — classify writes it, refix_gather reads it.
PRIOR_CODE_MARKER = "[PRIOR CODE: this turn's write, before the re-fix]"

# The rung-1 context marker (classify composes it): everything before the
# marker is conversation context for generation seats; the requirement the
# verifier chain echoes is the clean turn after it (ADR-048 isolation).
REQUEST_MARKER = "\n\nCurrent request: "


class Request(NamedTuple):
    """A round input cut at the serve's request marker: the text before it
    ("" when there is none), the user's ask, the serve's text after the
    ask, and whether the marker was there at all. Every reader of the
    marker cuts the round input here, so they all agree on where the ask
    is."""

    context: str
    ask: str
    after: str
    marked: bool

    @property
    def requirement(self) -> str:
        """The ask with the serve's text after it, as the verifiers echo."""
        return self.ask + self.after


def split_request(text: str) -> Request:
    """``text`` cut at its FIRST request marker (B-B): nothing the serve did
    not write sits at column 0 before it, so the first is the serve's. With
    no marker (no conversation) the ask starts the text. The ask is its
    first line and every line after it that carries the embedding prefix,
    with the prefix removed (``embed_ask`` inverted); the serve's own lines
    after the ask start at column 0 and end it."""
    index = text.find(REQUEST_MARKER)
    marked = index >= 0
    context = text[:index] if marked else ""
    rest = text[index + len(REQUEST_MARKER) :] if marked else text
    first, newline, remainder = rest.partition("\n")
    if not newline:
        return Request(context, first, "", marked)
    lines = remainder.split("\n")
    count = 0
    while count < len(lines) and lines[count].startswith(_EMBED):
        count += 1
    ask = "\n".join([first, *(line[len(_EMBED) :] for line in lines[:count])])
    after = "".join("\n" + line for line in lines[count:])
    return Request(context, ask, after, marked)


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)

# A ``[ran <command>]`` block header, with its optional failed/truncated
# variant and any inline trailing detail — shared by run_verdict (verdict
# prose) and classify (rung 2's failure-shape routing signal), issue #83 /
# convergent-fix rung 2.
_RAN_HEADER_RE = re.compile(r"^assistant: \[ran (.+?)( \((failed|truncated)\))?\](.*)$")

# The file a build turn writes, when it is not the file the ask names (#84):
# classify composes this one column-0 line between the conversation and the
# request marker, where the module map sits, so the gate checks the file
# shape will write. Only a whole column-0 line before the request marker
# counts; the conversation's lines all carry a role prefix or an indent, so
# neither the ask nor model text can produce it.
ROUTED_FILE_PREFIX = "The file for this request: "
_ROUTED_FILE_RE = re.compile(r"^" + re.escape(ROUTED_FILE_PREFIX) + r"(\S+)$")


def routed_file(context: str) -> str:
    """The routed destination line's file in ``context`` (the round input
    before its request marker), or "" when there is none; the last line
    wins."""
    found = ""
    for line in context.split("\n"):
        match = _ROUTED_FILE_RE.match(line)
        if match:
            found = match.group(1)
    return found


# The line the caller renders when even the bodyless headers of the write
# blocks it could not afford run out (#84): the rendering was cut, so a file
# that is not in view may still exist. Mirrors multi_write.RENDER_CUT_LINE
# (scripts do not import across the src boundary; a test pins the two equal).
RENDER_CUT_LINE = "assistant: [more files not shown]"

# A file block in the rendered context: conversation-written ([wrote ...])
# or client-read ([read ...], issue #83). '(truncated)' / '(failed)' /
# '(oversize)' / '(over-budget)' (C1, #145) variants are never
# materialized; a failed read line carries trailing reason text after ']'
# and so never matches the anchored $. A variant missing from this
# alternation isn't rejected — the non-greedy name-group absorbs "
# (variant)" into the "path" instead, and the header still matches as if
# unvariant, materializing a corrupted phantom file. Shared by every
# reader of the conversation workspace (#184: accept_gather, tests_gather,
# refix_gather) — one grammar, so a variant added for one consumer cannot
# drift from the others.
_FILE_HEADER_RE = re.compile(
    r"^assistant: \[(?:wrote|read) ([^\]]+?)"
    r"( \((?:truncated|failed|oversize|over-budget)\))?\]$"
)


def raw_workspace_entries(context: str) -> list[tuple[str, str]]:
    """Ordered (path as rendered, minus a leading ``./``, body) for every valid
    (non-variant) read/write block in ``context`` — the client's OWN path,
    absolute or relative, exactly as its tool call carried it; never
    truncated to a basename. ``workspace_entries`` (below) is what every
    consumer actually reads — it additionally strips a shared absolute
    prefix when one is present (#184 mechanism 1).

    Fenced block grammar (2026-07-10): body lines carry a two-space indent
    the renderer added; the indent is stripped on materialization and ANY
    other non-empty line ends the body. Headers live only at column 0, so a
    header lookalike inside untrusted file content strips back to plain
    content and can never materialize a phantom file.
    """
    entries: list[tuple[str, str]] = []
    lines = column_lines(context)
    index = 0
    while index < len(lines):
        header = _FILE_HEADER_RE.match(lines[index])
        index += 1
        if not header:
            continue
        body_lines = []
        while index < len(lines):
            line = lines[index]
            if line.startswith("  "):
                body_lines.append(line[2:])
            elif not line.strip():
                body_lines.append("")
            else:
                break
            index += 1
        if not header.group(2):
            # ``./todo/x.py`` and ``todo/x.py`` are one file: the sandbox
            # refuses a ``.`` component, so the spelling is dropped here
            path = header.group(1)
            while path.startswith("./"):
                path = path[2:]
            entries.append((path, "\n".join(body_lines).strip()))
    return entries


# A '[globbed ...]' block (issue #83 discovery grammar, serving_ensemble_
# caller._render_glob_block) — never itself materialized as workspace
# content (its header is a distinct shape from _FILE_HEADER_RE and its body
# is one path per line, not a file body), but read here PURELY as a
# structural signal for the workspace's true project root (#184 A1 rework,
# rule a): a repo-wide glob routinely spans several directories, which one
# or two read/write headers alone cannot.
_GLOB_HEADER_RE = re.compile(
    r"^assistant: \[globbed [^\]]+?( \((?:truncated|failed)\))?\]$"
)


def _glob_listing_paths(context: str) -> list[str]:
    """Path lines from the LATEST usable ``[globbed ...]`` block in
    ``context`` — "" (failed) blocks carry no real path lines and are
    skipped; a "(truncated)" listing's paths are still real and kept."""
    lines = column_lines(context)
    paths: list[str] = []
    index = 0
    while index < len(lines):
        header = _GLOB_HEADER_RE.match(lines[index])
        index += 1
        if not header:
            continue
        failed = header.group(1) == " (failed)"
        body: list[str] = []
        while index < len(lines) and lines[index].startswith("  "):
            body.append(lines[index][2:])
            index += 1
        if not failed:
            paths = body  # the LATEST block wins
    return paths


def accepted_test_places(target: str) -> set[str]:
    """The places a target's own test file may sit: beside it, under a
    ``tests/`` directory inside its directory, under ``tests/`` at the
    workspace root, or under the root ``tests/`` mirror of its package
    path. Anything else is some other project's file."""
    directory, _, base = target.rpartition("/")
    name = f"test_{base}"
    prefix = f"{directory}/" if directory else ""
    places = {f"{prefix}{name}", f"{prefix}tests/{name}", f"tests/{name}"}
    if directory:
        places.add(f"tests/{directory}/{name}")
    return places


def glob_listing_root(context: str) -> str:
    """Rule (a): the longest common directory of the client's own glob
    listing, when at least two of its paths are absolute — "" when no
    usable listing is visible, or it does not resolve past the filesystem
    root itself."""
    paths = [p for p in _glob_listing_paths(context) if p.startswith("/")]
    if len(paths) < 2:
        return ""
    root = posixpath.commonpath(paths)
    return root if root not in ("", "/") else ""


def _suffix_matched_root(abs_path: str, candidates: list[str]) -> str:
    """Rule (b): the prefix obtained by matching a KNOWN relative path (the
    ask's own named destination, or another header already relative in the
    same render) as a SUFFIX of ``abs_path`` — the longest candidate that
    matches wins (most specific). "" when none matches."""
    best = ""
    for candidate in candidates:
        if not candidate or candidate.startswith("/"):
            continue
        if abs_path.endswith("/" + candidate) and len(candidate) > len(best):
            best = candidate
    return abs_path[: -(len(best) + 1)] if best else ""


def _resolve_root(
    raw: list[tuple[str, str]], abs_paths: list[str], target_path: str, context: str
) -> tuple[str, str]:
    """(root, rule) — the priority ladder #184's A1 rework replaces the
    single "longest common directory" computation with:

    (a) the client's own ``[globbed ...]`` listing's common directory, when
        a useful one is visible;
    (b) for a SINGLE absolute header, the ask's own named destination or
        another already-relative header in the same render, matched as a
        SUFFIX of that absolute path — recovers the true root exactly when
        the client read the file it is about to edit (the arc's own
        motivating shape);
    (c) the longest common directory of 2+ absolute headers (unchanged);
    (d) none of the above resolves anything: "" — a lone header falls back
        to its bare basename (a recorded bound, not a silent guess: the
        caller reports this as the "basename" rule); 2+ headers with no
        common root stay absolute and UNRESOLVED — #184 A2's executor
        refusal is what makes that honest rather than a silent drop.
    """
    glob_root = glob_listing_root(context)
    if glob_root:
        return glob_root, "glob"
    if len(abs_paths) == 1:
        already_relative = [p for p, _ in raw if not p.startswith("/")]
        candidates = ([target_path] if target_path else []) + already_relative
        matched = _suffix_matched_root(abs_paths[0], candidates)
        if matched:
            return matched, "suffix-match"
        # (d) basename fallback: the dirname is the root to strip, which
        # always reduces `_relative_to_root` to the bare basename — the
        # pre-#184-A1-rework single-header behavior, just reported by name
        # now instead of silently reached.
        return abs_paths[0].rsplit("/", 1)[0], "basename"
    root = posixpath.commonpath(abs_paths)
    if root not in ("", "/"):
        return root, "common-prefix"
    return "", "unresolved"


def _relative_to_root(path: str, root: str) -> str:
    """``path`` with ``root`` stripped, when it actually shares it —
    unchanged otherwise (a relative header, or an absolute header sharing
    no common root with the others: left absolute on purpose, #184's
    path-safety check refuses to materialize it rather than guess)."""
    if not root:
        return path
    if path == root:
        return path.rsplit("/", 1)[-1]
    prefix = root + "/"
    return path[len(prefix) :] if path.startswith(prefix) else path


def resolve_workspace_entries(
    context: str, target_path: str = ""
) -> tuple[list[tuple[str, str]], str]:
    """(relativized entries, root_rule) — #184 A1's one workspace reader,
    with which rule resolved the root reported alongside (never silent):
    "none" (no absolute headers at all — every header was already
    relative), "glob", "suffix-match", "common-prefix", "basename" (a lone
    header, unresolved by (a)/(b)), or "unresolved" (2+ headers sharing no
    common root — left absolute; #184 A2 is what refuses on this rather
    than silently running an incomplete workspace)."""
    raw = raw_workspace_entries(context)
    abs_paths = [path for path, _ in raw if path.startswith("/")]
    if not abs_paths:
        return raw, "none"
    root, rule = _resolve_root(raw, abs_paths, target_path, context)
    return [(_relative_to_root(path, root), body) for path, body in raw], rule


def workspace_entries(context: str, target_path: str = "") -> list[tuple[str, str]]:
    """Ordered (RELATIVE path, body) for every read/write block in
    ``context`` (#184 mechanism 1) — see ``resolve_workspace_entries`` for
    the rule the root resolved by; this is the entries alone, for callers
    that do not need the rule reported."""
    return resolve_workspace_entries(context, target_path)[0]


def fold_workspace(entries: list[tuple[str, str]]) -> dict[str, str]:
    """{relative path: body}, folding ``entries`` in order — the last
    block for a given path wins. Keyed by the FULL relative path (#184
    mechanism 1), not a basename — two files sharing a basename in
    different directories no longer conflate."""
    files: dict[str, str] = {}
    for path, body in entries:
        files[path] = body
    return files


def workspace(context: str, target_path: str = "") -> dict[str, str]:
    """{relative path: body} for the sandbox — the one workspace reader
    (#184): shared by ``accept_gather`` (build routes), ``tests_gather``
    (write-tests, #98), and ``refix_gather`` (re-fix, #184)."""
    return fold_workspace(workspace_entries(context, target_path))


def workspace_unplaced_reason(names: list[str]) -> str:
    """The path-free refusal sentence for #184 A2: a workspace entry that
    survived root resolution still absolute (or escaping) never got
    materialized, and the brief's "refused, nothing materialized" bound
    was only half true — nothing turned the drop into a verdict, so the
    turn ran (and could ship) against a partial or empty workspace.
    ``names`` are bare basenames only, never the unplaceable path itself.
    Shared by ``accept_gate`` (build routes) and ``refix_envelope``
    (re-fix) so neither drifts from the other's wording."""
    listed = names[:3]
    joined = ", ".join(listed)
    remaining = len(names) - len(listed)
    if remaining > 0:
        joined += f", and {remaining} more"
    return (
        f"a workspace file could not be placed in the sandbox ({joined}); "
        "the original is unchanged"
    )


def payload(raw: str) -> dict[str, Any]:
    """The script-node stdin payload as a dict ({} on anything malformed)."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


class MultipleQueriesError(ValueError):
    """A selected child input carries more than one query (issue #202).

    One search runs per invocation; N queries compose via ``fan_out: true``
    (ADR-014), one child execution per query. Silent truncation would run
    one search and discard the rest with no signal.
    """

    def __init__(self, count: int) -> None:
        self.count = count
        super().__init__(f"child input carries {count} queries")


def child_input_value(data: dict[str, Any]) -> Any:
    """The child input under the script-node payload contract (issue #202).

    A root (no-dependency) script receives ``{"input": <value>, ...}``;
    both payload builders emit that shape (``agents/script_agent.py`` and
    ``core/execution/scripting/agent_runner.py``). A dependent script
    receives ScriptAgentInput (``{"input_data": "<value>",
    "dependencies": {...}}``, ADR-001), with input_data typed str. Returns
    the value under either key (input_data wins when both are present;
    the engine never ships both), or None when neither is present.
    """
    value = data.get("input_data")
    if value is None:
        value = data.get("input")
    return value


def query_from_value(value: Any) -> str:
    """The search query from a child-input value (issue #202).

    A str unwraps via _query_from_text (a JSON-encoded list is the
    input_key-selected array; empty means no query); a list applies the
    one-query-per-invocation rule (more than one item raises
    MultipleQueriesError); a dict recurses for its query key; anything
    else (None, bool, number) has no usable query.
    """
    if isinstance(value, str):
        return _query_from_text(value)
    if isinstance(value, list):
        return _query_from_list(value)
    if isinstance(value, dict):
        return extract_query(value)
    return ""


def _query_from_list(items: list[Any]) -> str:
    """The query from an input_key-selected array (issue #202)."""
    if not items:
        return ""
    if len(items) > 1:
        raise MultipleQueriesError(len(items))
    return _query_from_item(items[0])


def _query_from_item(value: Any) -> str:
    """The query from one array item or a direct query key."""
    if isinstance(value, str):
        return _query_from_text(value)
    if isinstance(value, dict):
        return extract_query(value)
    if isinstance(value, list):
        return _query_from_list(value)
    return ""


def _query_from_text(text: str) -> str:
    """The query from a child-input string (issue #202).

    The text may be the query itself, a JSON-encoded array (the
    input_key-selected array; empty means no query), or a JSON-encoded
    dict with its own query key. Anything else is used verbatim.
    """
    stripped = text.strip()
    if not stripped.startswith(("[", "{")):
        return stripped
    try:
        parsed: Any = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped
    if isinstance(parsed, list):
        return _query_from_list(parsed)
    if isinstance(parsed, dict):
        return extract_query(parsed)
    return stripped


def extract_query(payload: dict[str, Any]) -> str:
    """The search query from a script-node payload (issue #202).

    Precedence: a direct ``query`` key (flat or nested under
    ``parameters``, the orchestrator's dispatch convention), then a
    ``data`` prompt, then the child input under the payload contract
    (child_input_value).
    """
    if "query" in payload:
        return _query_from_item(payload["query"])
    parameters = payload.get("parameters") or {}
    if isinstance(parameters, dict) and "query" in parameters:
        return _query_from_item(parameters["query"])
    if isinstance(payload.get("data"), str):
        return _query_from_text(payload["data"])
    return query_from_value(child_input_value(payload))


def deps(payload_dict: dict[str, Any]) -> dict[str, Any]:
    """The ``dependencies`` mapping from a script-node payload."""
    value = payload_dict.get("dependencies", {})
    return value if isinstance(value, dict) else {}


def response(dep: Any) -> str:
    """A dependency node's response string ('' when absent, failed, or
    non-string).

    A failed or skipped dependency's ``response`` field is PRESENT but
    ``None`` (AgentResult's default) — not absent — so a bare
    ``.get("response", "")`` returns ``None``, and the non-string
    fallback below used to turn that into ``json.dumps(None)``: the
    literal three-byte string ``"null"``, which every downstream
    ``json.loads`` and code/text extractor accepts as real content
    (SF7: ``extract_code`` shipping "null" as a code deliverable). A
    ``None`` response is treated identically to an absent one instead.
    """
    if isinstance(dep, dict):
        resp = dep.get("response")
        if resp is None:
            return ""
        return resp if isinstance(resp, str) else json.dumps(resp)
    return ""


def terminal(text: str) -> str:
    """Peel sub-ensemble envelope layers (deliverable / output / results) to
    the terminal node's raw output.

    The last results node's own ``response`` is PRESENT but ``None`` for a
    failed/skipped terminal (SF7's honest-absence contract, extended here):
    ``node.get("response", "")`` only supplies the default when the key is
    ABSENT, so a present-but-null value used to flow through as ``None`` and
    make this function return it — violating its own ``-> str`` contract and
    crashing ``extract_code(terminal(...))`` with a ``TypeError`` (``re``
    against ``None``). Treated identically to an absent response: "".
    """
    current = text
    for _ in range(6):
        try:
            obj = json.loads(current)
        except (json.JSONDecodeError, TypeError):
            return current
        if not isinstance(obj, dict):
            return current
        if isinstance(obj.get("deliverable"), str):
            current = obj["deliverable"]
            continue
        if isinstance(obj.get("output"), str):
            current = obj["output"]
            continue
        results = obj.get("results")
        if isinstance(results, dict) and results:
            node = results[list(results.keys())[-1]]
            if isinstance(node, dict):
                node_response = node.get("response")
                current = node_response if isinstance(node_response, str) else ""
            else:
                current = str(node)
            continue
        return current
    return current


def extract_code(text: str, *, drop_test_blocks: bool = False) -> str:
    """The code deliverable from a (possibly chatty) seat response.

    Non-shell fenced blocks joined; falls back to all fences, then to the
    raw text. The ONE set of semantics for the gate, the envelope, and
    emit — divergent copies meant the gate could approve code that was not
    the code shipped.

    ``drop_test_blocks`` is for the CODE consumers only: seat models
    sometimes emit the code and a copy of the tests as two fences, and
    joining them ships a file with the test suite embedded. Pure-test
    blocks are dropped when a non-test block exists; the tests extraction
    never sets this (test blocks are its point).
    """
    tagged = _FENCE_RE.findall(text)
    blocks = [body for lang, body in tagged if lang.lower() not in SHELL_LANGS] or [
        body for _, body in tagged
    ]
    if drop_test_blocks and len(blocks) > 1:
        non_test = [block for block in blocks if not _is_pure_test_block(block)]
        blocks = non_test or blocks
    if blocks:
        return "\n".join(block.strip() for block in blocks)
    return text.strip()


def latest_ran_block(text: str) -> tuple[str, str, str, str] | None:
    """(command, variant, inline detail, body) of the LAST ``[ran ...]``
    block in ``text``, or ``None`` when no block is present.

    The body is the block's two-space-indented lines, de-indented (a blank
    line inside the body stays blank); untrusted output text can never be
    confused with block headers since headers live only at column 0 (fenced
    block grammar). Shared by run_verdict's verdict-prose parse and
    classify's rung-2 failure-shape classification — moved out of
    run_verdict so both read the identical block shape (no duplicate parser
    to drift).
    """
    lines = column_lines(text)
    found: tuple[int, re.Match[str]] | None = None
    for index, line in enumerate(lines):
        match = _RAN_HEADER_RE.match(line)
        if match:
            found = (index, match)
    if found is None:
        return None
    index, match = found
    body_lines: list[str] = []
    for line in lines[index + 1 :]:
        if line.startswith("  "):
            body_lines.append(line[2:])
        elif not line.strip():
            body_lines.append("")
        else:
            break
    command = match.group(1)
    variant = match.group(3) or ""
    detail = (match.group(4) or "").strip()
    return command, variant, detail, "\n".join(body_lines).strip()


def assign_target_names(target: ast.expr) -> set[str]:
    """Public plain-``Name`` targets an assignment target binds: a bare
    ``Name`` (excluding a leading underscore, same rule as def/class), or a
    ``Tuple``/``List`` of them for simple unpacking (``A, B = 1, 2``).
    Anything else — ``Attribute``, ``Subscript``, ``Starred`` — contributes
    no name, same as it always has for def/class (this function only ever
    ADDS names, never removes one the old rule already caught).

    Shared by ``refix_select`` (the re-fix smoke test's surface, #171) and
    ``accept_gather`` (an edit's prior-surface contract, #182 slice B-1) —
    moved here so both read one definition rather than two that could drift.
    """
    if isinstance(target, ast.Name):
        return set() if target.id.startswith("_") else {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in target.elts:
            names |= assign_target_names(elt)
        return names
    return set()


def public_top_level_names(tree: ast.Module) -> list[str]:
    """Every PUBLIC top-level binding a module makes: def/class names
    (#171 F-2), plus (#171 F-1 round 3, widened rather than skipped)
    plain-assignment targets — ``Assign`` and ``AnnAssign`` with a
    ``Name`` target, simple tuple/list unpacking included. A settings
    module's ``PORT = 8080`` is a public binding exactly the way a
    function name is; an edit that drops it must refuse for the same
    reason an edit that drops a function refuses. Import statements bind
    names too but are deliberately NOT surface here (never were) — an
    import-only module (an ``__init__`` re-export, say) has zero public
    bindings by this function's own definition.

    Round 2b fix 2 (independent confirmation review, #171): an
    ``AnnAssign`` with ``value is None`` — a bare annotation, ``PORT: int``
    with no ``= ...`` — binds NOTHING at module level; executing that
    statement alone creates no attribute. Including it put an
    unsatisfiable name in the surface (the prior module's OWN bare
    annotation could never satisfy ``hasattr(solution, "PORT")`` either),
    refusing legitimate fixes to sibling names for "dropping" something
    the prior never bound in the first place. Only an ``AnnAssign`` that
    actually assigns a value counts."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                names.add(node.name)
        elif isinstance(node, ast.Assign):
            for assign_target in node.targets:
                names |= assign_target_names(assign_target)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            names |= assign_target_names(node.target)
    return sorted(names)


def _is_pure_test_block(block: str) -> bool:
    """A parsed block whose top-level defs/classes are all test-named
    (imports and docstrings allowed). Non-parsing blocks are kept."""
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return False
    named = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not named:
        return False
    return all(
        node.name.startswith("test_") or node.name.startswith("Test") for node in named
    )


# --- the task grammar classify and the companion node share (#123) ---

# Tests as the OBJECT of the request (issue #98): a build verb directly
# asking for tests, or "tests for/of/against <target>". A trailing "with
# tests" mention stays a code turn — routing it here would ship only tests.
TESTS_PRIMARY_RE = re.compile(
    r"\b(?:write|add|create|generate|implement|build)\s+"
    r"(?:some\s+|unit\s+|more\s+|the\s+)?tests?\b"
    r"|\btests?\s+(?:for|of|against)\b",
    re.IGNORECASE,
)
FILE_RE = re.compile(
    r"\b([\w./-]+\.(?:py|js|ts|jsx|tsx|json|md|txt|ya?ml|sh|go|rs|java|c|cpp|h))\b"
)
# A structural build signal: an imperative verb that asks for code to be
# produced or changed. Word-boundaried so "add" does not fire on "address".
BUILD_RE = re.compile(
    r"\b(write|implement|create|build|generate|refactor|fix|add|code)\b",
    re.IGNORECASE,
)
# Chained fix-execution trigger: the task must be LED by a fix imperative —
# mid-sentence "existing"/"change" are ordinary build prose (PR #115
# review). Mirrors the caller's _FIX_CHAIN_RE; a regression test pins
# pattern and flags equal.
FIX_VERB_RE = re.compile(
    r"^\s*(?:fix|update|modify|refactor|edit|change)\b", re.IGNORECASE
)


def named_test_files(task: str) -> list[str]:
    """Every named test_*.py file, first-mention order, deduped."""
    files: list[str] = []
    for match in FILE_RE.finditer(task):
        path = match.group(1)
        if not path.rsplit("/", 1)[-1].startswith("test_"):
            continue
        if path.endswith(".py") and path not in files:
            files.append(path)
    return files


_NEGATION_RE = re.compile(r"\b(?:not|no|never|without)\b|n't", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"[.!?]\s|\n")
_PATH_TOKEN_STOP = " \t\r\n\"'`(),;"


def _written_as_given(task: str, match: re.Match[str]) -> bool:
    """Whether a named path is written as the client would resolve it: the
    whitespace-bounded token it sits in is the path itself, or the path
    behind one ``./``. ``FILE_RE`` keeps only the tail of ``/etc/x.py``,
    ``~/x.py``, ``C:/w/x.py``, ``../x.py`` and ``a\\x.py``; rewriting those
    to a workspace path would write somewhere the user never named."""
    start = match.start(1)
    while start > 0 and task[start - 1] not in _PATH_TOKEN_STOP:
        start -= 1
    token = task[start : match.end(1)]
    if token.startswith("./"):
        token = token[2:]
    return token == match.group(1)


def _negated(task: str, before: int) -> bool:
    """A negation word in the same sentence, ahead of the tests phrase."""
    sentence_start = 0
    for end in _SENTENCE_END_RE.finditer(task, 0, before):
        sentence_start = end.end()
    return bool(_NEGATION_RE.search(task[sentence_start:before]))


def tests_companion_file(task: str) -> str:
    """The test file a build-then-tests ask names, or ``""`` (#123).

    A companion ask is a build clause followed by a tests clause: the text
    before the first tests phrase holds a build verb (and no negation in its
    sentence) and the first named file, one ``.py`` source file; the ask
    names exactly one source file and exactly one ``test_*.py`` file, both
    written as plain workspace paths. Fix-led asks stay with the fix chain,
    and any other ask routes as it always did. The path keeps its
    directory."""
    tests_match = TESTS_PRIMARY_RE.search(task)
    if tests_match is None or FIX_VERB_RE.match(task):
        return ""
    first = FILE_RE.search(task)
    if (
        first is None
        or first.start() >= tests_match.start()
        or not first.group(1).endswith(".py")
        or first.group(1).rsplit("/", 1)[-1].startswith("test_")
        or not BUILD_RE.search(task[: tests_match.start()])
        or _negated(task, tests_match.start())
    ):
        return ""
    sources: set[str] = set()
    tests: list[re.Match[str]] = []
    for match in FILE_RE.finditer(task):
        path = match.group(1)
        if path.rsplit("/", 1)[-1].startswith("test_"):
            if path.endswith(".py") and all(m.group(1) != path for m in tests):
                tests.append(match)
        else:
            sources.add(path)
    if len(sources) != 1 or len(tests) != 1:
        return ""
    if not (_written_as_given(task, first) and _written_as_given(task, tests[0])):
        return ""
    return tests[0].group(1)


def dotted_module_name(filename: str) -> str:
    """The importable dotted module name for a workspace file's relative
    path (#184 A6): ``todo/util.py`` -> ``todo.util``; ``todo/__init__.py``
    -> ``todo`` (the package itself — a real ``import`` never resolves an
    ``__init__`` module by that name). "" when nothing importable is left
    (a root-level ``__init__.py``)."""
    stem = filename.rsplit(".", 1)[0]
    parts = stem.split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


class GlobListing(NamedTuple):
    """The turn's latest workspace listing: its paths, whether the caller's
    cap cut it, and whether it is unusable (a failed block that did not
    simply find nothing)."""

    paths: list[str]
    truncated: bool
    unusable: bool


_EMPTY_GLOB_LINE = "assistant: [globbed py (failed)] empty glob result"


def glob_listing(context: str) -> GlobListing | None:
    """The LATEST column-0 ``[globbed ...]`` block of ``context``, or
    ``None`` when there is none (#123). Same fenced grammar as classify's
    own reader: an indented lookalike inside a file body never counts."""
    lines = column_lines(context)
    start = -1
    for index, line in enumerate(lines):
        if line.startswith("assistant: [globbed "):
            start = index
    if start < 0:
        return None
    head = lines[start]
    paths: list[str] = []
    for line in lines[start + 1 :]:
        if not line.startswith("  "):
            break
        paths.append(line.strip())
    return GlobListing(
        paths=paths,
        truncated=head.endswith(" (truncated)]"),
        unusable=" (failed)]" in head and head != _EMPTY_GLOB_LINE,
    )


# The header stems of a complete listing: ``[globbed py]`` or the comma-joined
# ``[globbed a,b]``. The serve issues ``**/*<stem>*``, or ``**/*{a,b}*`` for
# several stems (``_glob_pattern`` and ``_GLOB_BRACE_PATTERN_RE`` in
# serving_ensemble_caller.py), so a file is listed when its basename contains
# some stem. A truncated or failed header does not match.
_LISTING_STEMS_RE = re.compile(
    r"^assistant: \[globbed ([A-Za-z_]\w*(?:,[A-Za-z_]\w*)*)\]$"
)


def _listing_could_show_an_init(context: str) -> bool:
    """The latest listing's header stems could have matched ``__init__.py``
    (some stem is a substring of that basename). Only then does a listing
    that shows none prove its root is not inside a package."""
    heads = [
        line
        for line in column_lines(context)
        if line.startswith("assistant: [globbed ")
    ]
    match = _LISTING_STEMS_RE.match(heads[-1]) if heads else None
    if match is None:
        return False
    return any(stem in "__init__.py" for stem in match.group(1).split(","))


def listing_is_established(context: str) -> bool:
    """The latest listing is complete, usable and could have shown an
    ``__init__.py``: the only listing whose root may be stripped off
    absolute paths (a root one level too deep looks the same otherwise).
    Shared by classify's module map and accept_gather's path identity."""
    listing = glob_listing(context)
    return (
        listing is not None
        and not listing.truncated
        and not listing.unusable
        and _listing_could_show_an_init(context)
    )
