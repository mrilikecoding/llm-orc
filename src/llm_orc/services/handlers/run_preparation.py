"""What a run does between its request and its executor (Arc 4).

The pieces the execution handler's one preparation step is built from:
the refusal and its envelope (ruling 10), the rows an unmet binding adds
to the report (ruling 3), the bind keys the closure does not name, and
the pull (ruling 4). The pull trusts only what it observed itself: a
dependency is resolved when the router answered ``loaded``, and the
listing is never re-read to decide.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from llm_orc.core.config.closure import Dependency
from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.providers.llama_server import PULL_POLL_S, PULL_TIMEOUT_S, router_client
from llm_orc.services.handlers.preflight import (
    RESOLVE,
    UNBLOCKING,
    DependencyReport,
    DependencyStatus,
)

NOT_EQUIPPED = "not_equipped"
INVALID_REQUEST = "invalid_request"
#: A remote that could not be reached or did not answer with a result.
REMOTE_ERROR = "remote_error"

#: What loading an ensemble definition can raise: a file that is not YAML,
#: or YAML that is not an ensemble.
LOAD_ERRORS = (
    KeyError,
    TypeError,
    ValueError,
    AttributeError,
    OSError,
    yaml.YAMLError,
)


# Not the slashes of a URL: a "//" and what follows a ":/" are left alone.
_ABSOLUTE_PATH = re.compile(r"(?<![\w.])(?<!:/)/(?!/)(?:[\w.\-~ ]+/)*[\w.\-]+")


def load_problem(error: Exception) -> str:
    """What was wrong with a definition that did not load, without the
    host path of the file it was read from: the serve's user and home
    must not reach a caller. A YAML error keeps the parser's problem and
    its line and column; a missing key is named as such; any other text
    has absolute paths replaced."""
    if isinstance(error, yaml.MarkedYAMLError):
        parts = [error.context, error.problem]
        text = " ".join(str(part) for part in parts if part)
        mark = error.problem_mark
        if mark is not None:
            text += f" (line {mark.line + 1}, column {mark.column + 1})"
        return text
    if isinstance(error, KeyError) and error.args:
        return _ABSOLUTE_PATH.sub("<path>", f"missing key {error.args[0]!r}")
    return _ABSOLUTE_PATH.sub("<path>", str(error))


def not_loadable_reason(
    loader: EnsembleLoader, directories: Iterable[Any], name: str
) -> str | None:
    """Why ensemble ``name`` is not found although a file for it exists, or
    None when no such file fails to load. Names the file relative to its
    directory and the loader's problem, with no host path."""
    for directory in directories:
        found = loader.find_unloadable(str(directory), name)
        if found is not None:
            file_name, error = found
            # the loader already names the ensemble; name it once
            problem = load_problem(error).removeprefix(f"Ensemble '{name}': ")
            return (
                f"Ensemble '{name}' exists ({file_name}) but does not load: {problem}"
            )
    return None


class ChildLoadError(Exception):
    """A child ensemble the closure walk reached did not load."""

    def __init__(self, reference: str, cause: Exception) -> None:
        super().__init__(
            f"child ensemble {reference!r} does not load: {load_problem(cause)}"
        )
        self.reference = reference


class RunRefusedError(Exception):
    """The run is refused before any agent starts."""

    def __init__(
        self,
        kind: str,
        message: str,
        dependencies: Sequence[DependencyReport] = (),
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.dependencies = list(dependencies)

    @property
    def error(self) -> dict[str, Any]:
        """The ``error`` object of the envelope."""
        return {
            "kind": self.kind,
            "message": self.message,
            "dependencies": [d.model_dump(mode="json") for d in self.dependencies],
        }

    def envelope(self) -> dict[str, Any]:
        """The result a refused run returns (ruling 10)."""
        return {
            "status": "error",
            "has_errors": True,
            "results": {},
            "deliverable": None,
            "error": self.error,
        }


@dataclass(frozen=True)
class MaterializedRoot:
    """A root loaded from a run layer, for a check that judges it without
    running it: the config, the manager view it resolves through, the
    project dir the view pairs with and the rows its bindings add."""

    config: Any
    manager: ConfigurationManager
    project_dir: Path | None
    extra_reports: list[DependencyReport] = field(default_factory=list)


class RootNotFoundError(ValueError):
    """A named root that no tier and no bundle holds."""

    def __init__(self, message: str, name: str) -> None:
        super().__init__(message)
        self.name = name


def unmet_binding_rows(unmet: Sequence[tuple[str, str]]) -> list[DependencyReport]:
    """A ``missing_profile`` row for each bind target the host lacks,
    reached ``via`` the binding, whether or not the host has the key."""
    status = DependencyStatus.MISSING_PROFILE
    return [
        DependencyReport(
            kind="profile",
            name=target,
            via=[f"bind:{key}"],
            status=status,
            resolve=RESOLVE[status],
            detail=f"no profile named {target!r} (bind target of {key!r})",
        )
        for key, target in unmet
    ]


def unnamed_bind_keys(
    bind: Mapping[str, str], dependencies: Sequence[Dependency]
) -> list[str]:
    """Bind keys no profile dependency in the closure names: a
    misspelled key must not run on the host's profile of the intended
    name."""
    named = {d.name for d in dependencies if d.kind == "profile"}
    return [key for key in bind if key not in named]


def only_pullable_unmet(reports: Sequence[DependencyReport]) -> bool:
    """Whether a pull could make the run runnable: every unmet dependency
    is ``pullable``. A pull is a download; none is made for a run that
    would be refused anyway."""
    return all(
        r.status in UNBLOCKING or r.status is DependencyStatus.PULLABLE for r in reports
    )


def _model_of(report: DependencyReport, profiles: Mapping[str, Any]) -> str:
    if report.kind == "model":
        return report.name
    return str(profiles.get(report.name, {}).get("model", ""))


async def pull_pullable(
    reports: Sequence[DependencyReport], profiles: Mapping[str, Any]
) -> tuple[list[DependencyReport], list[str]]:
    """Pull each ``pullable`` model once, off the event loop.

    Stops at the first pull that does not end ``loaded``: the run is
    refused anyway, and a further download could evict what was loaded.
    The models after it keep their ``pullable`` reports.

    Returns the reports (a dependency whose model answered ``loaded`` is
    ``ready``; any other answer leaves it ``pullable`` with the observed
    status in its detail) and the models that loaded.
    """
    models = sorted(
        {
            _model_of(r, profiles)
            for r in reports
            if r.status is DependencyStatus.PULLABLE
        }
        - {""}
    )
    outcomes: dict[str, tuple[bool, str]] = {}
    for model in models:
        outcomes[model] = await _pull_one(model)
        if not outcomes[model][0]:
            break
    loaded = [m for m, (ok, _) in outcomes.items() if ok]
    updated: list[DependencyReport] = []
    for report in reports:
        outcome = outcomes.get(_model_of(report, profiles))
        if report.status is not DependencyStatus.PULLABLE or outcome is None:
            updated.append(report)
        elif outcome[0]:
            updated.append(
                report.model_copy(
                    update={
                        "status": DependencyStatus.READY,
                        "resolve": RESOLVE[DependencyStatus.READY],
                        "detail": outcome[1],
                    }
                )
            )
        else:
            updated.append(
                report.model_copy(update={"detail": f"{report.detail}; {outcome[1]}"})
            )
    return updated, loaded


async def _pull_one(model: str) -> tuple[bool, str]:
    """``(loaded, what was observed)`` for one pull."""
    client = router_client()
    try:
        result = await asyncio.to_thread(
            client.pull, model, timeout_s=PULL_TIMEOUT_S, poll_s=PULL_POLL_S
        )
    except (OSError, ValueError) as e:
        return False, f"pull of {model!r} failed: {type(e).__name__}: {e}"
    status = str(result["status"])
    if status == "loaded":
        return True, f"pulled: model {model!r} loaded"
    extra = ""
    if result.get("failed"):
        extra = f" (failed, exit code {result.get('exit_code')})"
    return False, f"pull of {model!r} ended {status}{extra}"
