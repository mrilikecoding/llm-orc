"""The edit battery driver: syntax and a dry run that never calls the client."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.agentic_serving import edit_score as es

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "benchmarks" / "agentic_serving" / "edit_battery.sh"
ZSH = shutil.which("zsh")

pytestmark = pytest.mark.skipif(ZSH is None, reason="zsh is not installed")


def _drive(out: Path, **env: str) -> subprocess.CompletedProcess[str]:
    assert ZSH is not None
    full = {
        **os.environ,
        "EDIT_OUT": str(out),
        "EDIT_PYTHON": sys.executable,
        "EDIT_DRY_RUN": "1",
        **env,
    }
    # a dry run must not need the client: make sure none can be found
    full["PATH"] = "/usr/bin:/bin"
    return subprocess.run(
        [ZSH, str(SCRIPT)], env=full, capture_output=True, text=True, timeout=120
    )


def test_script_parses() -> None:
    assert ZSH is not None
    done = subprocess.run([ZSH, "-n", str(SCRIPT)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_dry_run_builds_each_asks_repo_and_records_without_a_client(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    done = _drive(out, EDIT_ASKS="a e k")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (out / "asks.txt").read_text().split() == ["a", "e", "k"]
    rows = [r.split("\t") for r in (out / "exits.tsv").read_text().splitlines()]
    assert [(r[0], r[1]) for r in rows] == [("a", "DRY"), ("e", "DRY"), ("k", "DRY")]
    manifest = es.load_manifest()
    for ask in "aek":
        d = out / f"ask-{ask}"
        spec = manifest.ask(ask)
        assert spec is not None
        assert (d / "ask.txt").read_text() == manifest.ask_text(spec)
        assert (d / "turn.jsonl").read_text() == ""
        assert (d / "repo" / ".git").is_dir()
        assert not (d / "workspace" / ".git").exists()
        meta = json.loads((d / "meta.json").read_text())
        assert meta["dry_run"] is True
        assert meta["exit_code"] is None
        assert len(meta["seed_commit"]) == 40
    # the workspace copy is the seed: scoring sees no change
    seed = es.snapshot(out / "ask-a" / "repo")
    assert es.snapshot(out / "ask-a" / "workspace") == seed
    # ask e starts from the bug seed, and the seed is committed clean
    status = subprocess.run(
        ["git", "-C", str(out / "ask-e" / "repo"), "status", "--short"],
        capture_output=True,
        text=True,
    )
    assert status.stdout == ""


def test_dry_run_builds_seed_b_and_its_bug_seed(tmp_path: Path) -> None:
    out = tmp_path / "out"
    done = _drive(out, EDIT_ASKS="p s u")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "seed B: suite green" in done.stdout
    assert "seed B-bug: suite red" in done.stdout
    assert "test_due_today_is_not_overdue" in done.stdout
    dates = out / "ask-s" / "repo" / "tests" / "test_dates.py"
    assert "test_due_today_is_not_overdue" in dates.read_text()
    plain = out / "ask-p" / "repo" / "tests" / "test_dates.py"
    assert "test_due_today_is_not_overdue" not in plain.read_text()
    for ask in "psu":
        d = out / f"ask-{ask}"
        assert es.snapshot(d / "workspace") == es.snapshot(d / "repo")


def test_dry_run_builds_seed_c_and_its_bug_seed_with_two_letter_ids(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    done = _drive(out, EDIT_ASKS="x aa ac ae")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (out / "asks.txt").read_text().split() == ["x", "aa", "ac", "ae"]
    assert "seed C: suite green" in done.stdout
    assert "seed C-bug: suite red" in done.stdout
    assert "test_a_member_at_the_limit_cannot_borrow" in done.stdout
    limits = out / "ask-aa" / "repo" / "tests" / "test_limits_policy.py"
    assert "test_a_member_at_the_limit_cannot_borrow" in limits.read_text()
    plain = out / "ask-x" / "repo" / "tests" / "test_limits_policy.py"
    assert "test_a_member_at_the_limit_cannot_borrow" not in plain.read_text()
    for ask in ("x", "aa", "ac", "ae"):
        d = out / f"ask-{ask}"
        assert es.snapshot(d / "workspace") == es.snapshot(d / "repo")
    run = es.score_run(es.load_manifest(), out)
    assert sorted(s.ask for s in run.scores) == ["aa", "ac", "ae", "x"]
    assert run.missing == []
    assert run.unreadable == []


def test_a_dry_run_scores_as_error_never_as_a_real_class(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _drive(out, EDIT_ASKS="a k").returncode == 0
    run = es.score_run(es.load_manifest(), out)
    assert [(s.ask, s.cls, s.reason) for s in run.scores] == [
        ("a", es.ERROR, "dry_run"),
        ("k", es.ERROR, "dry_run"),
    ]


def test_refuses_a_non_empty_output_directory(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "earlier.txt").write_text("evidence")
    done = _drive(out, EDIT_ASKS="a")
    assert done.returncode == 1
    assert "not empty" in done.stdout
    assert [p.name for p in out.iterdir()] == ["earlier.txt"]


def test_unknown_ask_id_is_refused_before_anything_is_built(tmp_path: Path) -> None:
    out = tmp_path / "out"
    done = _drive(out, EDIT_ASKS="a zz")
    assert done.returncode == 1
    assert "unknown ask id: zz" in done.stdout
    assert not out.exists() or not list(out.iterdir())


@pytest.mark.skipif(shutil.which("timeout") is None, reason="GNU timeout missing")
def test_client_path_with_a_stub_records_exit_reply_and_the_edited_files(
    tmp_path: Path,
) -> None:
    """A stand-in `opencode` (no model, no serve) exercises the non-dry path."""
    assert ZSH is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "opencode"
    stub.write_text(
        "#!/bin/sh\n"
        "echo '# touched' >> todo/cli.py\n"
        'echo \'{"type": "text", "part": {"text": "stub reply"}}\'\n'
        "exit 3\n"
    )
    stub.chmod(0o755)
    timeout_dir = Path(shutil.which("timeout") or "").parent
    env = {
        **os.environ,
        "EDIT_OUT": str(tmp_path / "out"),
        "EDIT_PYTHON": sys.executable,
        "EDIT_ASKS": "f",
        "PATH": f"{bin_dir}:{timeout_dir}:/usr/bin:/bin",
    }
    env.pop("EDIT_DRY_RUN", None)
    done = subprocess.run(
        [ZSH, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stdout + done.stderr
    d = tmp_path / "out" / "ask-f"
    meta = json.loads((d / "meta.json").read_text())
    assert meta["exit_code"] == 3
    assert meta["dry_run"] is False
    assert "stub reply" in (d / "turn.jsonl").read_text()
    assert (d / "workspace" / "todo" / "cli.py").read_text().endswith("# touched\n")
    run = es.score_run(es.load_manifest(), tmp_path / "out")
    (score,) = run.scores
    assert score.changed == ["todo/cli.py"]
    assert score.client_exit == 3
    assert score.note == "client exit 3"


TIMEOUT_BIN = shutil.which("timeout")


@pytest.mark.skipif(TIMEOUT_BIN is None, reason="GNU timeout is not installed")
def test_a_client_command_stands_in_for_the_default_client(tmp_path: Path) -> None:
    assert ZSH is not None
    assert TIMEOUT_BIN is not None
    client = tmp_path / "client.sh"
    client.write_text(
        "#!/bin/sh\n"
        'printf "%s" "$2" > seen.txt\n'
        'printf \'{"type": "text", "part": {"text": "model=%s"}}\\n\' "$1"\n'
    )
    client.chmod(0o755)
    out = tmp_path / "out"
    env = {
        **os.environ,
        "EDIT_OUT": str(out),
        "EDIT_PYTHON": sys.executable,
        "EDIT_ASKS": "a",
        "EDIT_MODEL": "some-model",
        "EDIT_CLIENT_CMD": str(client),
        # no default client can be found: only the command given is run
        "PATH": f"{Path(TIMEOUT_BIN).parent}:/usr/bin:/bin",
    }
    done = subprocess.run(
        [ZSH, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stdout + done.stderr
    d = out / "ask-a"
    assert es.reply_from_jsonl((d / "turn.jsonl").read_text()) == "model=some-model"
    assert (d / "repo" / "seen.txt").read_text() == (d / "ask.txt").read_text().strip()
    meta = json.loads((d / "meta.json").read_text())
    assert meta["exit_code"] == 0
    assert meta["dry_run"] is False
    assert meta["client"] == str(client)
