"""Serving-turn introspection — a light, vendor-neutral trace (WP-A8).

Built from the L0 engine's own execution result. The engine already returns
every node's output (and runs a performance-event queue + a usage collector);
this reads that surviving surface into a readable per-turn record so an operator
can see how each seat — and the model inside a dispatched seat — actually
behaved. It iterates to build understanding of the ensemble, which is the whole
point of the standing "don't build in a vacuum" grounding directive.

The trace sits above the model layer, so it is agnostic to the inference
backend (Ollama vs llama.cpp) and to any future observability backend: the same
per-node shape maps onto OpenTelemetry spans if a backend (Phoenix, Langfuse)
is later adopted. No new dependency, no infra.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from llm_orc.web.serving.token_estimate import projected_tokens_v2

_SNIPPET = 280

# Round-1 review NB-1 (#174): retaining the sub-ensemble failure family's
# whole `stderr` (below) made a trace row unbounded — `_snippet_cap()` only
# governs the plain `response` field, and `emit_turn_trace` has no size cap
# or rotation of its own. One live turn measured 4,003,475 bytes written to
# turns.jsonl (a seat wrote 4MB to stderr) against 3,418 bytes on main.
#
# 20,000 chars — ~70x the response snippet's default — is a generous
# multiple in the #114/#180 family's sense (small structured fields survive
# the cap whole; prose-sized ones still clip): big enough to hold a REAL
# pytest failure dump in full (a `-q` summary with several FAILED lines and
# a full assertion diff runs a few KB, comfortably under this), while still
# bounding the runaway case the measurement caught. Produced code controls
# the volume of an honest failure, so a legitimate traceback should never
# need more than this; `error` (producer-authored, one line) has no cap of
# its own and is kept whole regardless.
_STDERR_CAP = 20_000

# Round-2 review NB-5: keeping only the HEAD (`value[:_STDERR_CAP]`) lost
# the cause on anything oversized, because stderr's terminating exception
# (or, on a pytest-shaped dump, the FAILURES section / assertion diff /
# short summary) is always LAST — a log-then-raise probe that logged 20KB
# of retry warnings before raising lost `Traceback`, `RuntimeError`, and
# the actual cause entirely; a 113KB pytest-shaped dump lost all three of
# FAILURES/diff/summary the same way. Split retention instead: a HEAD slice
# for entry context (what was dispatched, the first sign of trouble) and a
# TAIL slice for the cause (the exception, the failing assertion, the
# summary line) — one is a fraction of `_STDERR_CAP`, sized for a command
# line and the first frames, not a proportional half-split of the budget;
# the other gets the rest of `_STDERR_CAP`, since the cause is usually the
# larger, more valuable chunk (a full traceback, a diff, several FAILED
# lines). An explicit elision marker sits between the two slices so a
# reader can tell content was cut rather than the dump merely ending there.
_STDERR_HEAD_CAP = 4_000
_STDERR_TAIL_CAP = _STDERR_CAP - _STDERR_HEAD_CAP


def _snippet_cap() -> int:
    """The response clip length: readable-short by default,
    ``LLM_ORC_SERVE_TRACE_SNIPPET`` raises it for live diagnosis."""
    raw = os.environ.get("LLM_ORC_SERVE_TRACE_SNIPPET", "")
    try:
        return int(raw) if raw else _SNIPPET
    except ValueError:
        return _SNIPPET


def _snippet(value: Any) -> str:
    cap = _snippet_cap()
    text = value if isinstance(value, str) else json.dumps(value)
    text = " ".join(text.split())
    return text if len(text) <= cap else text[:cap] + "…"


def _capped_stderr(value: str) -> str:
    """``value`` clipped to ``_STDERR_CAP``, whitespace intact — unlike
    ``_snippet``, this is a traceback: line structure IS the content, so it
    is never whitespace-collapsed.

    Head-and-tail split (#174 round-2 NB-5), not a single head clip: the
    terminating exception/summary that makes stderr diagnosable is always
    LAST, so a head-only clip loses it on anything oversized. The elided
    span is named explicitly (never a bare ``…``) so a reader can tell
    content was cut, not that the dump simply ended there.
    """
    if len(value) <= _STDERR_CAP:
        return value
    omitted = len(value) - _STDERR_HEAD_CAP - _STDERR_TAIL_CAP
    marker = f"\n…[{omitted} chars elided]…\n"
    return value[:_STDERR_HEAD_CAP] + marker + value[-_STDERR_TAIL_CAP:]


def _child_results(response: Any) -> dict[str, Any] | None:
    """The child ensemble's node results when ``response`` is a dispatched
    seat's serialized child result — so the trace can show the model's real
    output inside the seat, not just the seat's opaque envelope string."""
    if not isinstance(response, str):
        return None
    try:
        child = json.loads(response)
    except json.JSONDecodeError:
        return None
    results = child.get("results") if isinstance(child, dict) else None
    return results if isinstance(results, dict) else None


def _child_usage(response: Any) -> dict[str, Any]:
    """Per-agent usage dicts (``metadata.usage.agents``) from a dispatched
    seat's serialized child result — the same parse ``_child_results`` does,
    read again for the usage side (C2, #145): the raw ``prompt_eval_count``
    Ollama returns is the only direct signal a truncated prompt was
    actually sent (no seat sets ``num_ctx``, so runtime truncation is
    otherwise unobservable). ``{}`` when the response is absent,
    unparseable, or carries no usage."""
    if not isinstance(response, str):
        return {}
    try:
        child = json.loads(response)
    except json.JSONDecodeError:
        return {}
    metadata = child.get("metadata") if isinstance(child, dict) else None
    usage = metadata.get("usage") if isinstance(metadata, dict) else None
    agents = usage.get("agents") if isinstance(usage, dict) else None
    return agents if isinstance(agents, dict) else {}


def _usage_counts(usage: Any) -> dict[str, int]:
    """``{"prompt_eval_count": N, "eval_count": N}`` from one agent's raw
    usage dict (ollama.py's ``_record_usage`` idiom) — only the keys Ollama
    actually returned survive, so a call that fell back to the text-length
    estimate contributes nothing (the honest absence of a truncation
    signal, not a fabricated one)."""
    if not isinstance(usage, dict):
        return {}
    counts: dict[str, int] = {}
    for key in ("prompt_eval_count", "eval_count"):
        value = usage.get(key)
        if isinstance(value, int):
            counts[key] = value
    return counts


def _diagnostics(response: Any) -> dict[str, Any] | None:
    """The envelope's structured ``diagnostics`` dict when ``response`` is a
    (possibly output-wrapped) envelope JSON. The small typed verdict fields —
    accept, held_round, tests_pass/adequate — survive verbatim so a battery
    post-mortem can answer gate questions the snippet cap otherwise eats
    (issue #114); prose-sized string values still clip."""
    if not isinstance(response, str):
        return None
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    for candidate in (data, data.get("output")):
        if isinstance(candidate, dict):
            diagnostics = candidate.get("diagnostics")
            if isinstance(diagnostics, dict):
                return {
                    key: _snippet(value) if isinstance(value, str) else value
                    for key, value in diagnostics.items()
                }
    return None


_CHAIN_PLAN_KEYS = ("chain", "step_index", "target")


def _chain_plan(response: Any) -> dict[str, Any] | None:
    """The classify node's ``{chain, step_index, target}`` routing decision,
    read from its FULL response (before snippeting) so the values survive
    un-clipped — mirrors ``_diagnostics``. ``None`` when the response is
    absent, unparseable, or missing a routing key (e.g. a toolless/short-
    circuit turn that never runs the serving ensemble)."""
    if not isinstance(response, str):
        return None
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not all(key in data for key in _CHAIN_PLAN_KEYS):
        return None
    return {key: data[key] for key in _CHAIN_PLAN_KEYS}


def _seat_entry(name: str, node: Any, usage: Any = None) -> dict[str, Any]:
    """One child-node trace entry: snippeted response plus the structured
    envelope diagnostics when the node carries them, plus (C2, #145) the
    raw prompt_eval_count/eval_count when the caller found usage for this
    agent in the child ensemble's own metadata."""
    response = node.get("response") if isinstance(node, dict) else node
    entry: dict[str, Any] = {"node": name, "response": _snippet(response)}
    diagnostics = _diagnostics(response)
    if diagnostics is not None:
        entry["diagnostics"] = diagnostics
    entry.update(_engine_failure_fields(node))
    entry.update(_usage_counts(usage))
    return entry


def _classify_response(results: dict[str, Any]) -> Any:
    """The classify node's raw (un-snippeted) response, for ``_chain_plan``
    to read its routing decision from — ``None`` when the results carry no
    classify node."""
    classify_node = results.get("classify")
    return classify_node.get("response") if isinstance(classify_node, dict) else None


def _top_level_usage(result_dict: dict[str, Any]) -> dict[str, Any]:
    """``metadata.usage.agents`` from the execution result, or ``{}`` when
    absent (C2, #145) — the parent ensemble's OWN agents' usage, distinct
    from a dispatched seat's nested child usage (``_child_usage``)."""
    metadata = result_dict.get("metadata")
    usage = metadata.get("usage") if isinstance(metadata, dict) else None
    agents = usage.get("agents") if isinstance(usage, dict) else None
    return agents if isinstance(agents, dict) else {}


def _engine_failure_fields(node: Any) -> dict[str, str]:
    """The engine wrap's whole ``error`` and (#174) ``stderr`` strings, keyed
    only when present as non-empty strings; ``{}`` when ``node`` carries no
    failure text.

    Two producers of the same fact, both read here (fail-closed-
    composition). The current contract (AgentDispatcher's B2, nested
    under ``payload`` by the addendum 2026-09-23): a script's own crash
    is recorded as ``status: "failed"`` with ``error`` on the node, and
    every OTHER field from the script's own failure JSON (``stderr``,
    and producer-specific fields like web_searcher's ``backend``) nested
    under the node's own ``payload`` key — ``response`` is ``None``, so
    there is nothing to parse there any more. Checked first, since it is
    what the live engine actually produces today; a flat (pre-addendum,
    or hand-built) shape with these fields directly on the node is still
    read as a fallback.

    Older callers (and the unit harness) that hand a node straight
    through with the engine's wrapped-JSON ``response`` and no top-level
    ``status``/``error`` are still read the old way, as a fallback:
    recognised positively by the wrap's own keys, not by matching text —
    the ``execute_with_schema_json`` dispatch-level wrap carries ``error``
    alone; the sub-ensemble ``ScriptAgent.execute`` failure family
    (``{success, error, stderr}``) carries both, and its real payload —
    the traceback — is in ``stderr``, which used to survive only as a
    280-char snippet (#168 kept ``error`` whole; #174 does the same for
    ``stderr``, up to ``_STDERR_CAP`` — review round 1 NB-1: unlike
    ``error``, which is producer-authored and short, ``stderr`` is
    arbitrary subprocess output with no bound of its own). Every other
    shape keeps the snippet and nothing else.
    """
    fields: dict[str, str] = {}
    if isinstance(node, dict) and node.get("status") == "failed":
        # addendum 2026-09-23: AgentDispatcher nests a failed script's
        # structured payload (stderr, producer-specific fields) under
        # its own "payload" key rather than merging it onto the node —
        # engine-owned keys are reserved, so a script's own "status" or
        # "error" can never shadow the record's real ones. Read the
        # nested shape first; a flat shape (pre-addendum record, or a
        # hand-built fixture) is still read as a fallback.
        payload = node.get("payload")
        source = {**node, **payload} if isinstance(payload, dict) else node
        fields.update(_failure_text_fields(source))
    response = node.get("response") if isinstance(node, dict) else node
    parsed = _parsed_dict(response)
    if parsed is None:
        return fields
    for key, value in _failure_text_fields(parsed).items():
        fields.setdefault(key, value)
    return fields


def _parsed_dict(response: Any) -> dict[str, Any] | None:
    """``response`` parsed to a dict, or ``None`` when it isn't a string
    or doesn't parse to one."""
    if not isinstance(response, str):
        return None
    try:
        parsed = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _failure_text_fields(source: dict[str, Any]) -> dict[str, str]:
    """``error``/``stderr`` from ``source``, keyed only when present as
    non-empty strings — the two failure-text keys both the node itself
    (B2) and a parsed ``response`` wrap may carry, ``stderr`` capped."""
    fields: dict[str, str] = {}
    error = source.get("error")
    if isinstance(error, str) and error:
        fields["error"] = error
    stderr = source.get("stderr")
    if isinstance(stderr, str) and stderr:
        fields["stderr"] = _capped_stderr(stderr)
    return fields


def _node_entry(name: str, node: Any, top_usage: dict[str, Any]) -> dict[str, Any]:
    """One top-level node's trace entry, plus (C2, #145) its own
    prompt_eval_count/eval_count from ``top_usage`` and — when the node is
    a dispatched seat — its nested seat entries with the child ensemble's
    own per-agent usage."""
    response = node.get("response") if isinstance(node, dict) else None
    entry: dict[str, Any] = {
        "node": name,
        "status": node.get("status", "ok") if isinstance(node, dict) else "?",
        "response": _snippet(response),
    }
    # #168 review round 1: sanitising the wire is only defensible because the
    # operator keeps the full text here — and it did not. The engine's failure
    # wrap runs 302-310 characters on a real checkout, so the 280-char snippet
    # clipped the residue ("returned non-zero exit status 1") off EVERY node,
    # leaving the operator with less than the client used to get. The error
    # (and #174: stderr) fields are recorded whole; the snippet still governs
    # everything else.
    entry.update(_engine_failure_fields(node))
    entry.update(_usage_counts(top_usage.get(name)))
    child = _child_results(response)
    if child is not None:
        child_usage = _child_usage(response)
        entry["seat"] = [
            _seat_entry(child_name, child_node, child_usage.get(child_name))
            for child_name, child_node in child.items()
        ]
    return entry


# Runtime truncation backstop (#151's core; review round 2 Part 2, #145).
# token_estimate.projected_tokens_v2 is a PRE-FLIGHT guard on the read
# accumulator — a held read's projected size can still admit while the
# ACTUAL dispatched prompt (system/role wrapping, conversation history the
# accumulator doesn't project over) crosses the real model window. This is
# the general backstop no pre-flight estimator can evade: compare Ollama's
# own recorded prompt_eval_count (C2) against the projected size of what
# classify actually dispatched, and flag the turn when either trigger
# fires.
#
# WINDOW = 40,960: the model's context window. Hardcoded rather than
# server-queried — no seat sets num_ctx today, so 40,960 is qwen3:8b's own
# default (measured, not configured). #151's remainder: this stays open
# for a server-queried window and threshold re-measurement whenever the
# model or window changes.
WINDOW = 40960

# DIVISION OF LABOR (review round 3 blocker C): trigger 1 catches deep
# overflow on LARGE (near-window) projections; trigger 2 catches the
# measured discard SIGNATURE, also gated to large projections. Both
# triggers now share the SAME near-window gate — round 2's ungated
# trigger 1 false-positived on small, legitimate calls (a deferred
# decide-child ~40 tokens, a run-verdict child ~260 tokens, other tiny
# deferred calls) whose ratio dips low purely from small-N overhead
# (header/template tokens dominating a tiny real prompt), never from
# truncation. Gating both on "the dispatched prompt was plausibly
# near-window sized" (projected > WINDOW * 0.8) means NEITHER trigger can
# ever fire for a small call, regardless of its ratio.
_NEAR_WINDOW_FRACTION = 0.8

# Trigger 1 (deep overflow, caught directly on ratio, near-window only):
# review round 3 minor 1 — the measured in-window floor for estimator
# v2's most over-projected density class (CJK+code) came in at 0.438,
# leaving only ~4% headroom at the round-2 threshold of 0.42. Lowered to
# 0.35 (~25% headroom below the measured floor). Coverage of the
# borderline ratio band [0.35, 0.438) that trigger 1 alone no longer
# reaches is NOT lost: the measured discard signature (prompt_eval_count
# landing at almost exactly half the window) still lands there via
# trigger 2, independent of ratio — a projected prompt >= 48K already has
# a discard-signature ratio <= 0.43, and trigger 2 fires the SAME instant
# regardless of which side of 0.35 it lands on.
_DEEP_TRUNCATION_RATIO = 0.35

# Trigger 2 (the measured discard SIGNATURE, caught directly): both real
# captured over-window prompts returned EXACTLY 20,482 = 40,960 // 2 + 2,
# regardless of how far over the window the real prompt was — Ollama's
# truncation halves the window, not a proportional cut, so ratio alone
# (trigger 1) undersells how confidently identifiable this shape is. The
# +/-64 band absorbs template/rounding variation across model versions.
_DISCARD_SIGNATURE_BAND = 64

# RESIDUAL (documented, not eliminated): a false positive requires BOTH
# prompt_eval_count landing within the signature band of half-window AND
# the estimator over-projecting the real prompt by more than 1/0.35 = 2.86x
# simultaneously — on the single most over-projected measured density
# class (CJK+code, ~2.15x), the real token count would ALSO have to land
# within the 128-wide band purely by chance, on the order of ~0.3% of
# plausible real-token sizes for that class. This fails SAFE: a false
# positive is a loud, retryable refusal — never a silently corrupted
# answer.


def _dispatch_input(classify_response: Any) -> str:
    """classify's own composed ``dispatch_input`` — the closest available
    proxy for what the seat actually dispatched. The seat's own
    role_prompt/system wrapping is a roughly-fixed per-agent overhead this
    doesn't capture, but dispatch_input carries the UNBOUNDED, variable
    component (conversation history, held read bodies) that is the actual
    truncation risk."""
    if not isinstance(classify_response, str):
        return ""
    try:
        data = json.loads(classify_response)
    except json.JSONDecodeError:
        return ""
    return str(data.get("dispatch_input", "")) if isinstance(data, dict) else ""


def _truncation_detected(prompt_eval_count: int, projected_prompt_tokens: int) -> bool:
    """Dual trigger (review rounds 2-3 Part 2/blocker C, #151's core) —
    refuse when EITHER fires. Both share the near-window gate (review
    round 3 blocker C: an ungated trigger 1 false-positived on small,
    legitimate calls). See the module-level constants above for the
    derivation of each threshold and the documented residual."""
    if projected_prompt_tokens <= WINDOW * _NEAR_WINDOW_FRACTION:
        return False
    if prompt_eval_count < projected_prompt_tokens * _DEEP_TRUNCATION_RATIO:
        return True
    return abs(prompt_eval_count - WINDOW // 2) <= _DISCARD_SIGNATURE_BAND


def _prompt_eval_counts(nodes: list[dict[str, Any]]) -> list[int]:
    """Every recorded prompt_eval_count in this turn's trace — top-level
    agent calls and nested seat-child calls alike (C2's recording seam)."""
    counts: list[int] = []
    for node in nodes:
        value = node.get("prompt_eval_count")
        if isinstance(value, int):
            counts.append(value)
        for seat_entry in node.get("seat", ()) or ():
            seat_value = (
                seat_entry.get("prompt_eval_count")
                if isinstance(seat_entry, dict)
                else None
            )
            if isinstance(seat_value, int):
                counts.append(seat_value)
    return counts


def _truncation_check(
    nodes: list[dict[str, Any]], classify_response: Any
) -> dict[str, Any] | None:
    """The turn's truncation verdict, or ``None`` when nothing indicates
    truncation — including when there is no dispatch_input or no recorded
    usage to check at all (never a false positive on absent data).

    Checks only ``max(counts)`` against the seat's projection (review
    round 4) — NOT every recorded count. A turn can carry several usage-
    bearing calls (the seat that actually answered from the big
    dispatch_input, plus small siblings like a decide child ~40 tokens
    or a verdict child ~260 tokens with their own, unrelated, genuinely
    small prompts). Comparing a small sibling's own prompt_eval_count
    against the BIG projection false-fires: a legitimately near-ceiling
    session (exactly the state this feature exists to produce, since the
    read accumulator admits up to _READ_TOKEN_BUDGET, close to the
    trigger near-window gate) would otherwise discard a correct answer
    just because an unrelated small call's count looks tiny next to the
    big prompt's projection. Truncation always lands on the call that
    received the big prompt, so the maximum recorded count is the only
    one that can ever be that call.
    """
    dispatch_input = _dispatch_input(classify_response)
    if not dispatch_input:
        return None
    projected = projected_tokens_v2(dispatch_input)
    counts = _prompt_eval_counts(nodes)
    if not counts or not _truncation_detected(max(counts), projected):
        return None
    return {"projected_prompt_tokens": projected, "prompt_eval_counts": counts}


def build_turn_trace(ensemble_name: str, result_dict: dict[str, Any]) -> dict[str, Any]:
    """Per-node introspection from the engine's execution result."""
    results = result_dict.get("results", {})
    top_usage = _top_level_usage(result_dict)
    nodes: list[dict[str, Any]] = []
    classify_response: Any = None
    if isinstance(results, dict):
        classify_response = _classify_response(results)
        nodes = [_node_entry(name, node, top_usage) for name, node in results.items()]
    trace: dict[str, Any] = {
        "ensemble": ensemble_name,
        "execution_order": result_dict.get("execution_order", []),
        "nodes": nodes,
    }
    if result_dict.get("status") == "suspended":
        # the turn waits on the client: the calls it asked for, by id
        trace["status"] = "suspended"
        trace["pending"] = [c.get("id") for c in result_dict.get("pending") or []]
    chain_plan = _chain_plan(classify_response)
    if chain_plan is not None:
        trace["chain_plan"] = chain_plan
    truncation = _truncation_check(nodes, classify_response)
    if truncation is not None:
        trace["truncation_detected"] = True
        trace["truncation_detail"] = truncation
    return trace


def summarize_turn_trace(trace: dict[str, Any]) -> str:
    order = trace.get("execution_order") or [n["node"] for n in trace["nodes"]]
    return f"[serve-trace] {trace['ensemble']}: {' -> '.join(order)}"


def emit_turn_trace(
    ensemble_name: str,
    result_dict: dict[str, Any],
    root: Path,
    self_read_round: int = 0,
    turn_id: str | None = None,
) -> dict[str, Any]:
    """Build the turn trace, append it to ``<root>/turns.jsonl``, and write a
    one-line summary to stderr. Returns the trace so callers/tests can inspect
    it. Tracing must never break the serve, so IO failures are swallowed.

    ``turn_id`` (#183) is the id the turn's rows in ``node-times.jsonl`` carry,
    so the two files join; absent when the turn wrote no node times.

    ``self_read_round`` (#144, pre-flight finding 10c): a non-zero value
    marks an in-process self-read re-entry pass, so instruments counting
    traces as turns can collapse the extra passes instead of over-counting.
    """
    try:
        trace = build_turn_trace(ensemble_name, result_dict)
    except Exception:  # noqa: BLE001 — tracing must never break the serve
        trace = {"ensemble": ensemble_name, "execution_order": [], "nodes": []}
    if self_read_round:
        trace["self_read_round"] = self_read_round
    if turn_id is not None:
        trace["turn"] = turn_id
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "turns.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(trace) + "\n")
        sys.stderr.write(summarize_turn_trace(trace) + "\n")
    except OSError:
        pass
    return trace


def emit_read_continuation_trace(
    root: Path, path: str, offset: int, ensemble_name: str = "serving"
) -> None:
    """A model-free trace row for an offset-continuation read emission
    (#153, design v1.1 pre-flight major 4): the continuation pass never
    runs the pipeline, so without this row a multi-part stitched turn
    would be invisible to the instruments. IO failures are swallowed,
    same as ``emit_turn_trace``."""
    row = {
        "ensemble": ensemble_name,
        "execution_order": [],
        "nodes": [],
        "read_continuation": {"path": path, "offset": offset},
    }
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "turns.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
    except OSError:
        pass
