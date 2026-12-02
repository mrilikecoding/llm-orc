"""A memo for model nodes: one result per node for every run of a scope.

A turn with a client effect is several requests, and each request runs the
ensemble again from the top. A script node repeats itself; a sampled model
node does not, and it can take minutes. The memo stores a model node's
successful result under a key and returns the stored result on later runs.

The caller attaches a ``MemoContext`` to the root executor. ``scope`` is an
opaque string the caller chooses (the serve uses its turn salt); the engine
never makes one up, and with no context attached nothing is stored or read.
A caller that wants several samples of one node puts a sample index in the
scope.

One file per key lives in the context's directory. A file is written to a
temporary name and linked into place, so a half-written entry is never
visible and two runs that compute the same node at once end on one result.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_orc.core.execution.node_events import NodePath

logger = logging.getLogger(__name__)

ENTRY_SUFFIX = ".json"
TEMP_SUFFIX = ".tmp"
DEFAULT_MAX_AGE_S = 24 * 60 * 60.0

# The prompt-side facts of a model call that a prompt-truncation check reads.
# They are kept with the entry and shown again on a hit; nothing that counts
# as spend (token totals, cost, duration) is kept.
USAGE_FACT_KEYS = ("prompt_eval_count", "eval_count")
_warned_directories: set[str] = set()

# Agent config fields that do not change what the model is asked or which
# model answers. Every other field of the profile-merged config is in the
# config digest, so a field added later makes the key miss rather than
# answer from an old entry.
_NOT_IN_CONFIG_DIGEST = frozenset(
    {
        "name",  # the node path is in the key
        "depends_on",  # their results are in the input digest
        "input_key",  # selects which result is the input: in the input digest
        "input_scope",  # shapes the input: in the input digest
        "when",  # decides whether the node runs, not what it is asked
        "on_dependency_failure",  # likewise
        "fan_out",  # the chunk a fan-out instance reads is in its input
        "timeout_seconds",  # bounds the wait, not the answer
    }
)


@dataclass(frozen=True)
class MemoContext:
    """Where a run keeps model node results, and which runs share them."""

    scope: str
    directory: Path

    def __post_init__(self) -> None:
        if not isinstance(self.scope, str) or not self.scope:
            msg = "scope must be a non-empty string: it keeps runs apart"
            raise ValueError(msg)

    def key(self, path: NodePath, input_text: str, config: dict[str, Any]) -> str:
        """The key of the node at ``path`` with this input and config.

        Same scope, path (loop iteration included), input and config give
        the same key; a change to any of the four gives another."""
        payload = json.dumps(
            [self.scope, list(path), input_digest(input_text), config_digest(config)],
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def lookup(self, key: str) -> MemoEntry | None:
        """The stored result under ``key``; a missing, unreadable or
        malformed entry is a miss."""
        return _read(self._entry_path(key))

    def store(self, key: str, entry: MemoEntry) -> MemoEntry:
        """Keep ``entry`` unless a result is already stored, and return the
        one that is stored, so every run of the key ends on the same result.

        An unreadable entry (it takes damage to the disk, since entries are
        flushed before they are linked) is replaced, and runs that race over
        one may each return their own result once.

        A directory that cannot be written to costs the memo, not the run:
        the entry is returned as it came, and the first such failure in a
        directory is logged, and the next one after a store that worked."""
        final = self._entry_path(key)
        temp = final.with_name(f"{key}.{os.getpid()}.{uuid.uuid4().hex}{TEMP_SUFFIX}")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            _write_durably(temp, json.dumps(entry.to_dict()))
            stored = _link_or_read_winner(temp, final, entry)
            _warned_directories.discard(str(self.directory))
            return stored
        except OSError:
            self._warn_once(key)
            return entry
        finally:
            with contextlib.suppress(OSError):
                temp.unlink()

    def _warn_once(self, key: str) -> None:
        where = str(self.directory)
        if where in _warned_directories:
            return
        _warned_directories.add(where)
        logger.warning(
            "memo entry %s could not be stored in %s; further failures in this "
            "directory are not logged",
            key,
            where,
            exc_info=True,
        )

    def _entry_path(self, key: str) -> Path:
        return self.directory / f"{key}{ENTRY_SUFFIX}"


@dataclass(frozen=True)
class MemoEntry:
    """What a model node returned: the response, whether a fallback model
    produced it, and the prompt-side usage facts of the call (``usage``,
    only ``USAGE_FACT_KEYS``). Spend is not kept: a hit costs no tokens."""

    response: str
    model_substituted: bool = False
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "response": self.response,
            "model_substituted": self.model_substituted,
            "usage": self.usage,
        }


def input_digest(input_text: str) -> str:
    """Digest of the text a model node is given.

    For a model node that text is already its dependencies reduced to their
    responses (a failed or skipped dependency is rendered as its status and
    reason) beside the base input, so one digest of it is the digest of
    exactly what the model reads."""
    return hashlib.sha256(input_text.encode()).hexdigest()


def config_digest(config: dict[str, Any]) -> str:
    """Digest of what a model node asks and of whom it asks.

    ``config`` is the node's config with its model profile folded in, so
    the prompt (``system_prompt``), the seat (``model_profile``, ``model``,
    ``provider``, ``fallback_model_profile`` and whatever the profile names,
    such as a base URL) and the options (``temperature``, ``max_tokens``,
    ``options``, ``response_format``, ``output_format``) are all in. A
    profile edited between runs therefore misses too. Fields that only
    route, guard or bound the node (``_NOT_IN_CONFIG_DIGEST``) are left out.
    """
    kept = {k: v for k, v in config.items() if k not in _NOT_IN_CONFIG_DIGEST}
    text = json.dumps(kept, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def is_storable(response: str) -> bool:
    """Whether a response may be kept for the whole scope.

    An empty or whitespace-only response is a failure in disguise: kept, it
    would be returned on every later run of the scope."""
    return bool(response.strip())


def hit_the_length_limit(model_instance: Any) -> bool:
    """Whether the model's last call stopped at its token limit: a partial
    answer, which is not kept. An absent or unknown reason is not a limit."""
    get = getattr(model_instance, "get_last_usage", None)
    usage = get() if callable(get) else None
    return isinstance(usage, dict) and usage.get("finish_reason") == "length"


def usage_facts(model_instance: Any) -> dict[str, int]:
    """The ``USAGE_FACT_KEYS`` a model instance reported for its last call."""
    get = getattr(model_instance, "get_last_usage", None)
    usage = get() if callable(get) else None
    if not isinstance(usage, dict):
        return {}
    return {
        key: usage[key]
        for key in USAGE_FACT_KEYS
        if isinstance(usage.get(key), int) and not isinstance(usage[key], bool)
    }


def _write_durably(file: Path, text: str) -> None:
    """Write ``text`` and flush it to disk before the file is linked in, so a
    power loss cannot leave a linked entry that is empty or partial."""
    with file.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _link_or_read_winner(temp: Path, final: Path, entry: MemoEntry) -> MemoEntry:
    """Link ``temp`` in as ``final`` unless a readable entry is there, and
    return what is stored. An unreadable entry is replaced by ``entry``."""
    try:
        os.link(temp, final)
    except FileExistsError:
        winner = _read(final)
        if winner is not None:
            return winner
        os.replace(temp, final)
    return entry


def prune(
    directory: Path,
    max_age_s: float = DEFAULT_MAX_AGE_S,
    now: float | None = None,
) -> int:
    """Remove entries (and stray temporary files) older than ``max_age_s``
    seconds; return how many were removed. A missing directory is empty."""
    cutoff = (time.time() if now is None else now) - max_age_s
    removed = 0
    try:
        files = [
            p for p in directory.iterdir() if p.suffix in (ENTRY_SUFFIX, TEMP_SUFFIX)
        ]
    except OSError:
        return 0
    for file in files:
        try:
            if file.stat().st_mtime < cutoff:
                file.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def _read(file: Path) -> MemoEntry | None:
    try:
        data = json.loads(file.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    response = data.get("response")
    substituted = data.get("model_substituted", False)
    usage = data.get("usage", {})
    if not isinstance(response, str) or not isinstance(substituted, bool):
        return None
    if not isinstance(usage, dict) or not all(
        isinstance(v, int) for v in usage.values()
    ):
        return None
    return MemoEntry(response=response, model_substituted=substituted, usage=usage)
