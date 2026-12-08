"""What the serving caller does for ``client:`` nodes of an ensemble.

The engine knows kinds and neutral arguments. Everything specific to a client
lives here: which of its tools runs a command or writes a file, the argument
names that tool takes, how a ledger of answered calls is read back from the
message history, and what keeps one turn's call ids apart from another's.

A turn's nonce does two jobs. It is a random token the serve draws on the first
request of a turn and carries in every effect call id it issues, and it is the
scope of the memo that keeps a model node's first answer for the later
requests of the turn. A later request reads the nonce back from the effect
calls of the turn's assistant messages; a turn that shows two nonces, or an
effect id of the wrong shape, is not guessed at and ends like an unmatched
answer.

The ledger joins an assistant tool call to its tool result by id, and only for
calls after the turn boundary. A record's arguments are the command the client
was asked to run, read from the assistant's own tool call in the history, so a
client that edits the echoed command produces a record the node refuses. A
write is read back the same way, as its path and the SHA-256 of the content the
client was asked to write.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llm_orc.core.execution.effects import (
    ID_PREFIX,
    NONCE_LENGTH,
    EffectContext,
    EffectRecord,
    nonce_of,
)
from llm_orc.core.execution.ensemble_execution import EnsembleExecutor
from llm_orc.core.execution.memo import MemoContext
from llm_orc.web.serving.chunks import (
    ClientToolCall,
    Completion,
    ContentDelta,
    OrchestratorChunk,
    ToolCallInvocation,
)

#: What a run result keeps of the client's output: the TAIL, as main's ``[ran]``
#: block does (``_RUN_OUTPUT_CAP`` in the caller), since pytest and ruff print
#: their summary last. A test pins the two bounds equal.
OUTPUT_CAP = 4096

RUN = "run"
WRITE = "write"
BASH_TOOL = "bash"
BASH_TOOL_CANDIDATES = ("bash", "shell", "terminal", "Bash")

# issue #83 tool mapping: resolve against the client's advertised tool names;
# candidates cover the common client vocabularies. The serve's own writes and
# the ``write`` effect use the same tool and argument names.
WRITE_TOOL = "write"
WRITE_TOOL_CANDIDATES = ("write", "write_file", "Write")

#: Kind to the client's tool: its name candidates and the fallback name when
#: none is advertised.
_TOOLS: dict[str, tuple[tuple[str, ...], str]] = {
    RUN: (BASH_TOOL_CANDIDATES, BASH_TOOL),
    WRITE: (WRITE_TOOL_CANDIDATES, WRITE_TOOL),
}

MISMATCH_TEXT = (
    "Refused: the client's answer does not match the command that was "
    "issued, so nothing was reported."
)
_MISMATCH_MARK = "does not match the call that was issued"
NO_RUN_TOOL_TEXT = (
    "Refused: the serve found no tool it knows how to run commands with "
    f"(it looks for {', '.join(BASH_TOOL_CANDIDATES)}), so nothing was run."
)
NO_WRITE_TOOL_TEXT = (
    "Refused: the serve found no tool it knows how to write files with "
    f"(it looks for {', '.join(WRITE_TOOL_CANDIDATES)}), so nothing was written."
)
_NO_TOOL_TEXT = {RUN: NO_RUN_TOOL_TEXT, WRITE: NO_WRITE_TOOL_TEXT}
UNMATCHED_TEXT = (
    "The client did not return the call the serve issued, so nothing was reported."
)


def client_tool(
    tools: Sequence[Any], candidates: tuple[str, ...], fallback: str
) -> str:
    """The first advertised candidate tool name, else the fallback."""
    advertised = set()
    for tool in tools or ():
        function = tool.get("function", {}) if isinstance(tool, dict) else {}
        name = function.get("name")
        if isinstance(name, str):
            advertised.add(name)
    for candidate in candidates:
        if candidate in advertised:
            return candidate
    return fallback


def is_effect_call(call: Any) -> bool:
    """A tool call this module issued: its id carries the effect prefix."""
    return isinstance(call, dict) and _is_effect_id(call.get("id"))


def bash_tool(tools: Sequence[Any]) -> str:
    """The client's shell tool, for the fix chain's own run (not an effect)."""
    return client_tool(tools, BASH_TOOL_CANDIDATES, BASH_TOOL)


def legacy_only(messages: Sequence[Any]) -> list[Any]:
    """The messages without the results of effect calls, so a run the ledger
    owns never enters the ``[ran ...]`` text grammar."""
    return [m for m in messages if not _is_effect_id(getattr(m, "tool_call_id", None))]


def _is_effect_id(call_id: Any) -> bool:
    return isinstance(call_id, str) and call_id.startswith(ID_PREFIX)


def turn_salt(messages: Sequence[Any], boundary: int) -> str:
    """A digest of the boundary user message and its place among the user
    messages, so the same ask twice in a session gets different call ids."""
    items = list(messages)
    ordinal = sum(1 for m in items[: boundary + 1] if _role(m) == "user")
    content = _text(items[boundary]) if 0 <= boundary < len(items) else ""
    return hashlib.sha256(f"{ordinal}\n{content}".encode()).hexdigest()[:24]


def turn_nonce(messages: Sequence[Any], boundary: int) -> str | None:
    """The nonce of the turn after ``boundary``: the one its assistant effect
    calls carry, or a new random one when it has issued none yet.

    Only assistant tool calls after the boundary are read. A tool result's id
    is not a source, and a call from before the boundary belongs to another
    turn. Returns None, a turn that cannot be read, when the calls carry two
    nonces or an id has the effect prefix and is not shaped like one of ours."""
    found: set[str] = set()
    for message in list(messages)[boundary + 1 :]:
        for call in getattr(message, "tool_calls", ()) or ():
            if not is_effect_call(call):
                continue
            nonce = nonce_of(call["id"])
            if nonce is None:
                return None
            found.add(nonce)
    if len(found) > 1:
        return None
    return found.pop() if found else secrets.token_hex(NONCE_LENGTH // 2)


def unreadable_turn() -> dict[str, Any]:
    """The outcome of a turn whose nonce could not be read: it ends like an
    unmatched answer, and nothing runs from a guess."""
    return {"finish": True, "content": UNMATCHED_TEXT}


def attach(
    executor: EnsembleExecutor,
    messages: Sequence[Any],
    boundary: int,
    nonce: str,
    memo_directory: Path,
    round_index: int = 0,
) -> list[Any]:
    """Answer ``client:`` nodes of this request's run from the history, and
    keep its model nodes' results under the turn's nonce. Returns the turn's
    messages (after the boundary), which ``outcome`` reads.

    ``round_index`` is the self-read round of the request: rounds are separate
    runs of the ensemble that are not replays of each other, so each has its
    own scope."""
    executor.attach_effect_context(build_context(messages, boundary, nonce))
    executor.attach_memo_context(
        MemoContext(scope=f"{nonce}:{round_index}", directory=memo_directory)
    )
    return list(messages)[boundary + 1 :]


def build_context(messages: Sequence[Any], boundary: int, nonce: str) -> EffectContext:
    """The effect context of one request: the ledger of this turn's answered
    calls, the turn's salt and the turn's nonce."""
    items = list(messages)
    return EffectContext(
        ledger=_ledger(items[boundary + 1 :]),
        turn_salt=turn_salt(items, boundary),
        nonce=nonce,
    )


def _role(message: Any) -> Any:
    return getattr(message, "role", None)


def _text(message: Any) -> str:
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else ""


def _asked(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The kind and neutral arguments of an effect call as the client was
    asked to make it. A call that is not one of ours has the kind ``unknown``
    and no arguments, which no node's call matches."""
    function = call.get("function", {})
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (json.JSONDecodeError, TypeError):
        return "unknown", {}
    if not isinstance(arguments, dict):
        return "unknown", {}
    name = function.get("name")
    if name in (*BASH_TOOL_CANDIDATES, BASH_TOOL):
        return RUN, {"command": arguments.get("command")}
    path, content = arguments.get("filePath"), arguments.get("content")
    if name in (*WRITE_TOOL_CANDIDATES, WRITE_TOOL) and isinstance(content, str):
        try:
            digest = hashlib.sha256(content.encode()).hexdigest()
        except UnicodeEncodeError:  # a lone surrogate is not text a file holds
            return "unknown", {}
        if isinstance(path, str):
            return WRITE, {"path": path, "sha256": digest}
    return "unknown", {}


def _capped(output: str) -> str:
    """``output`` as it enters a record: whole when it fits, else its last
    ``OUTPUT_CAP`` characters from the first whole line, as main renders it."""
    body = output.strip()
    if len(body) <= OUTPUT_CAP:
        return output
    tail = body[-OUTPUT_CAP:]
    cut = tail.find("\n")
    return tail[cut + 1 :] if cut >= 0 else tail


def _ledger(post_boundary: list[Any]) -> dict[str, EffectRecord]:
    """Answered effect calls, read in message order. A result counts only
    after the call it answers (one that came first is not an answer), and the
    first result for a call is the answer: a later one for the same id is
    ignored, since the client has already said what that call returned."""
    asked: dict[str, tuple[str, dict[str, Any]]] = {}
    ledger: dict[str, EffectRecord] = {}
    for message in post_boundary:
        for call in getattr(message, "tool_calls", ()) or ():
            if is_effect_call(call):
                asked[call["id"]] = _asked(call)
        call_id = getattr(message, "tool_call_id", None)
        if _role(message) == "tool" and call_id in asked and call_id not in ledger:
            kind, args = asked[call_id]
            ledger[call_id] = EffectRecord(call_id, kind, args, _capped(_text(message)))
    return ledger


def orphan_text(last: Any, turn: Sequence[Any]) -> str | None:
    """The reply for a tool result that answers nothing the serve asked, or
    None when it follows an assistant call of the turn. ``last`` is the final
    message; a result with an effect id, or with no assistant tool call in the
    turn at all, is never passed on as the reply."""
    if _is_effect_id(getattr(last, "tool_call_id", None)):
        return UNMATCHED_TEXT
    if not any(getattr(m, "tool_calls", None) for m in turn):
        return UNMATCHED_TEXT
    return None


def outcome(
    result: dict[str, Any], served: dict[str, Any], turn: Sequence[Any] = ()
) -> dict[str, Any]:
    """The serve outcome of a run: the calls a suspended run waits on, else
    ``served`` (the terminal node's outcome).

    Suspension is tested before anything reads the terminal node, which a
    suspended run does not have. A run that is suspended with errors still
    sends its calls: the answer is owed, and the failures are in the trace.
    The calls are not sent when ``turn`` already shows the client answering
    something the ledger cannot match: asking again would repeat for ever.
    """
    if result.get("status") == "suspended":
        pending = list(result.get("pending") or [])
        if _unmatched_answer(list(turn), [str(p.get("id")) for p in pending]):
            return {"finish": True, "content": UNMATCHED_TEXT}
        return {"finish": False, "effects": pending}
    return _refused_answer(result, served)


def _run_shaped(call: Any) -> bool:
    """A run tool call, as the caller reads one: a command and no filePath."""
    function = call.get("function", {}) if isinstance(call, dict) else {}
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (json.JSONDecodeError, TypeError):
        return False
    return (
        isinstance(arguments, dict)
        and bool(arguments.get("command"))
        and "filePath" not in arguments
    )


def _unmatched_answer(turn: list[Any], pending: list[str]) -> bool:
    """Whether this turn has an answer a pending call cannot be blamed on.

    The line between asking again and ending: a call whose result never came
    is asked again, same id, as often as the client asks. Once the turn holds
    a tool result that is not in the ledger and belongs to a run, to an
    effect call, or to no call at all, or a pending id the turn issued
    already is followed by any tool result, asking again would only meet the
    same history. A result in the ledger that no node used (an old call, from
    before the turn's salt shifted) does not count.
    """
    calls: dict[str, tuple[int, Any]] = {}
    for index, message in enumerate(turn):
        for call in getattr(message, "tool_calls", ()) or ():
            if isinstance(call, dict) and isinstance(call.get("id"), str):
                calls.setdefault(call["id"], (index, call))
    answered = _ledger(turn)
    results = [
        (index, getattr(message, "tool_call_id", None))
        for index, message in enumerate(turn)
        if _role(message) == "tool"
    ]
    for _, call_id in results:
        if call_id in answered:
            continue
        issued = calls.get(call_id) if isinstance(call_id, str) else None
        if issued is None or is_effect_call(issued[1]) or _run_shaped(issued[1]):
            return True
    return any(
        pending_id in calls
        and any(index > calls[pending_id][0] for index, _ in results)
        for pending_id in pending
    )


def _advertised(tools: Sequence[Any]) -> set[str]:
    names = set()
    for tool in tools or ():
        function = tool.get("function", {}) if isinstance(tool, dict) else {}
        if isinstance(function.get("name"), str):
            names.add(function["name"])
    return names


def effect_chunks(
    effects: list[dict[str, Any]], tools: Sequence[Any]
) -> list[OrchestratorChunk]:
    """One tool call per pending effect, carrying the deterministic id.

    A client that advertises tools and none of the candidates for an effect's
    kind is not sent an invented one: the turn ends saying so. With no tools
    advertised at all the fallback name is used, as the fix chain's run does.
    """
    invocations: list[ToolCallInvocation] = []
    advertised = _advertised(tools)
    for effect in effects:
        kind = effect.get("kind")
        arguments = _arguments(effect)
        if kind not in _TOOLS or arguments is None:
            continue
        candidates, fallback = _TOOLS[kind]
        if advertised and not advertised.intersection(candidates):
            return _refusal_chunks(_NO_TOOL_TEXT[kind])
        invocations.append(
            ToolCallInvocation(
                id=effect["id"],
                name=client_tool(tools, candidates, fallback),
                arguments=json.dumps(arguments),
            )
        )
    if not invocations:
        return _refusal_chunks(
            "Refused: the run waits on a call the client cannot be asked to make."
        )
    return [ClientToolCall(tool_calls=tuple(invocations))]


def _arguments(effect: dict[str, Any]) -> dict[str, str] | None:
    """The arguments of the client's tool call for ``effect``, or None when
    the effect lacks what its kind needs."""
    if effect.get("kind") == WRITE:
        path, content = effect.get("path"), effect.get("content")
        if isinstance(path, str) and isinstance(content, str):
            return {"filePath": path, "content": content}
        return None
    command = effect.get("command")
    if isinstance(command, str):
        return {"command": command, "description": f"Run {command.split()[0]}"}
    return None


def _refusal_chunks(text: str) -> list[OrchestratorChunk]:
    return [ContentDelta(content=text), Completion(finish_reason="stop")]


def _refused_answer(result: dict[str, Any], outcome: dict[str, Any]) -> dict[str, Any]:
    """An honest text for a turn that ended on a mismatched record with no
    answer of its own: the client's output is never passed on."""
    if not outcome.get("finish") or outcome.get("content"):
        return outcome
    results = result.get("results", {})
    for node in results.values() if isinstance(results, dict) else ():
        error = node.get("error") if isinstance(node, dict) else None
        if isinstance(error, str) and _MISMATCH_MARK in error:
            return {"finish": True, "content": MISMATCH_TEXT}
    return outcome
