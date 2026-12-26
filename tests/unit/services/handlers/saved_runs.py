"""Run folders on disk, and counts of what reading them touches."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.services.handlers.artifact_handler import ArtifactHandler

FIRST = "20260101-100000-000"
SECOND = "20260102-100000-000"
THIRD = "20260103-100000-000"


def save(artifacts: Path, run_id: str, record: Any = None) -> Path:
    """A run folder; a ``str`` record is written as it is, and ``False``
    leaves the folder half saved."""
    folder = artifacts / run_id
    folder.mkdir(parents=True)
    if record is False:
        (folder / "execution.md").write_text("half")
        return folder
    if record is None:
        record = {"status": "completed", "results": {}}
    text = record if isinstance(record, str) else json.dumps(record)
    (folder / "execution.json").write_text(text)
    return folder


@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LLM_ORC_STATE_DIR", str(tmp_path / "state"))
    folder = tmp_path / "state" / "artifacts"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def read_zone() -> Iterator[None]:
    """The reader's zone, five and a half hours ahead of UTC."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("TZ", "Asia/Kolkata")
        time.tzset()
        yield
    time.tzset()


@pytest.fixture
def handler(tmp_path: Path) -> ArtifactHandler:
    config = ConfigurationManager(project_dir=tmp_path, provision=False)
    return ArtifactHandler(config_manager=config)


@dataclass
class Touched:
    records_opened: list[str] = field(default_factory=list)
    folders_scanned: list[str] = field(default_factory=list)
    stats: int = 0


_watching: list[Touched] = []


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if not _watching:
        return
    if event == "open" and str(args[0]).endswith("execution.json"):
        _watching[-1].records_opened.append(str(args[0]))
    elif event in ("os.scandir", "os.listdir"):
        _watching[-1].folders_scanned.append(str(args[0]))


sys.addaudithook(_audit)


@contextmanager
def touching() -> Iterator[Touched]:
    """What is opened, scanned and stat'ed inside the block."""
    touched = Touched()
    stat = os.stat

    def counted(*args: Any, **kwargs: Any) -> os.stat_result:
        touched.stats += 1
        return stat(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(os, "stat", counted)
        _watching.append(touched)
        try:
            yield touched
        finally:
            _watching.pop()
