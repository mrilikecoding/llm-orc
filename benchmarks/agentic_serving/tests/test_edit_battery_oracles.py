"""Validation of the edit battery's oracles against known solutions.

Per ask: the reference passes, the untouched seed fails (ask k is the other way
round: the untouched seed is the right outcome), every wrong solution fails,
and every alternate correct solution passes. A wrong solution that passes is a
false accept; an alternate that fails is a false reject. Both are defects in
the oracle, found here rather than in a live run.

Solutions are patches over the seed in ``edit_battery_data/<ask>/``: ``ref``,
``alt-*`` and ``wrong-*``. They are test data and never ship to a workspace.
"""

from __future__ import annotations

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from benchmarks.agentic_serving import edit_score as es
from benchmarks.agentic_serving.tests import edit_battery_once as once

DATA = Path(__file__).parent / "edit_battery_data"
MANIFEST = es.load_manifest()
ASKS = [a.id for a in MANIFEST.asks]
NO_CHANGE_ASKS = [a.id for a in MANIFEST.asks if a.expect_no_change]
_TIMEOUT = 60


def _patches(ask: str, prefix: str) -> list[str]:
    return (
        sorted(p.stem for p in (DATA / ask).glob(f"{prefix}*.patch"))
        if (DATA / ask).is_dir()
        else []
    )


def _verdict(ask: str, name: str | None) -> tuple[str, str]:
    """(oracle state, suite state) for the seed plus the named patch."""
    spec = MANIFEST.ask(ask)
    assert spec is not None
    with tempfile.TemporaryDirectory(prefix="edit-oracle-test-") as tmp:
        ws = Path(tmp) / "ws"
        es.materialize_seed(MANIFEST, spec.seed, ws)
        if name is not None:
            subprocess.run(
                ["git", "apply", str(DATA / ask / f"{name}.patch")],
                cwd=ws,
                check=True,
                capture_output=True,
            )
        oracle = MANIFEST.root / spec.oracle
        seed = Path(tmp) / "seed"
        es.materialize_seed(MANIFEST, spec.seed, seed)
        changed = es.diff_snapshots(es.snapshot(seed), es.snapshot(ws)).all
        run = es.run_pytest_in_copy(
            ws,
            oracle=oracle,
            timeout=_TIMEOUT,
            changed=changed,
            seed_tests=es.seed_test_files(MANIFEST, spec),
        )
        state = es.oracle_state(run, es.count_oracle_tests(oracle))
        if state != "pass" or name is None:
            return state, "not_run"
        suite = es.run_pytest_in_copy(ws, timeout=_TIMEOUT)
        if es.suite_state(suite) == "green":
            if es.missing_seed_tests(MANIFEST, spec, suite):
                return state, "missing_seed_tests"
            if es.original_seed_failures(MANIFEST, spec, ws, suite, _TIMEOUT):
                return state, "original_seed_tests_fail"
        return state, es.suite_state(suite)


def _run_all() -> list[list[str | None]]:
    jobs: list[tuple[str, str | None]] = []
    for ask in ASKS:
        jobs.append((ask, None))
        jobs += [(ask, n) for p in ("ref", "alt-", "wrong-") for n in _patches(ask, p)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda job: _verdict(*job), jobs))
    return [[a, n, *r] for (a, n), r in zip(jobs, results, strict=True)]


@pytest.fixture(scope="module")
def verdicts(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[tuple[str, str | None], tuple[str, str]]:
    # Once per test session, not once per xdist worker.
    rows = once.shared_result(
        once.session_dir(tmp_path_factory), "edit-battery-oracle-verdicts", _run_all
    )
    return {(r[0], r[1]): (str(r[2]), str(r[3])) for r in rows}


@pytest.mark.parametrize("ask", [a for a in ASKS if a not in NO_CHANGE_ASKS])
def test_reference_passes_and_the_seed_fails(
    verdicts: dict[tuple[str, str | None], tuple[str, str]], ask: str
) -> None:
    assert verdicts[(ask, "ref")] == ("pass", "green")
    assert verdicts[(ask, None)][0] == "fail"


@pytest.mark.parametrize("ask", NO_CHANGE_ASKS)
def test_no_change_ask_untouched_seed_passes_its_oracle(
    verdicts: dict[tuple[str, str | None], tuple[str, str]], ask: str
) -> None:
    assert verdicts[(ask, None)][0] == "pass"
    assert not (DATA / ask / "ref.patch").exists()


@pytest.mark.parametrize("ask", ASKS)
def test_at_least_two_wrong_solutions_and_all_are_rejected(
    verdicts: dict[tuple[str, str | None], tuple[str, str]], ask: str
) -> None:
    wrong = _patches(ask, "wrong-")
    assert len(wrong) >= 2
    # rejected: the oracle fails it, or the oracle passes it and the result
    # still is not a green suite with every seed test present
    got = {
        name: "rejected"
        if verdicts[(ask, name)][0] == "fail"
        or (verdicts[(ask, name)][0] == "pass" and verdicts[(ask, name)][1] != "green")
        else verdicts[(ask, name)]
        for name in wrong
    }
    assert got == dict.fromkeys(wrong, "rejected")


@pytest.mark.parametrize(
    "ask",
    ["a", "c", "d", "g", "i", "m", "n", "o", "p", "q", "r", "s", "t", "v", "w"]
    + ["x", "y", "z", "aa", "ab", "ad", "ae"]
    + ["af", "ag", "ah", "ai", "aj", "al", "am"],
)
def test_a_second_correct_reading_passes(
    verdicts: dict[tuple[str, str | None], tuple[str, str]], ask: str
) -> None:
    alts = _patches(ask, "alt-")
    assert alts
    for name in alts:
        assert verdicts[(ask, name)] == ("pass", "green"), name


SEED_C_ASKS = [a.id for a in MANIFEST.asks if a.seed in ("C", "C-bug", "D", "D-bug")]


@pytest.mark.parametrize("ask", SEED_C_ASKS)
def test_seed_c_asks_have_four_wrong_solutions(ask: str) -> None:
    assert len(_patches(ask, "wrong-")) >= 4


SEED_D_ASKS = [a.id for a in MANIFEST.asks if a.seed in ("D", "D-bug")]


@pytest.mark.parametrize("ask", SEED_D_ASKS)
def test_seed_d_asks_have_five_wrong_solutions(ask: str) -> None:
    assert len(_patches(ask, "wrong-")) >= 5


@pytest.mark.parametrize("ask", [a for a in SEED_C_ASKS if a not in NO_CHANGE_ASKS])
def test_seed_c_asks_have_two_alternate_solutions(ask: str) -> None:
    assert len(_patches(ask, "alt-")) >= 2


def test_every_patch_in_the_data_directory_belongs_to_an_ask() -> None:
    assert sorted(p.name for p in DATA.iterdir() if p.is_dir()) == sorted(ASKS)
    for ask in ASKS:
        for patch in (DATA / ask).glob("*.patch"):
            assert patch.stem == "ref" or patch.stem.startswith(
                ("alt-", "wrong-", "field-", "suite-")
            )
