"""The memo against real profiles, odd configs, odd replies and races."""

from __future__ import annotations

import errno
import logging
import os
from pathlib import Path
from typing import Any

import pytest

from llm_orc.core.execution.memo import MemoContext, MemoEntry
from llm_orc.core.execution.phases import agent_dispatcher
from tests.unit.core.execution.effect_helpers import RecordingSink
from tests.unit.core.execution.memo_helpers import (
    Sampler,
    response_of,
    run_memo,
    run_together,
    seat_ensemble,
    write_profiles,
)

PROFILE = {"model": "mock-a", "provider": "mock"}


def _memo(tmp_path: Path) -> MemoContext:
    return MemoContext(scope="turn-1", directory=tmp_path / "memo")


def _files(memo: MemoContext) -> list[Path]:
    return sorted(memo.directory.glob("*.json")) if memo.directory.exists() else []


async def _two_runs(
    tmp_path: Path,
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    **seat: Any,
) -> Sampler:
    """Run one ensemble twice with the project's profiles edited between."""
    sampler = Sampler()
    project = tmp_path / "project"
    for profiles in (before, after):
        write_profiles(project, profiles)
        await run_memo(
            seat_ensemble(**seat), sampler, _memo(tmp_path), project_dir=project
        )
    return sampler


class TestProfileContentsAreInTheKey:
    @pytest.mark.asyncio
    async def test_an_unchanged_profile_is_a_hit(self, tmp_path: Path) -> None:
        sampler = await _two_runs(tmp_path, {"p": PROFILE}, {"p": PROFILE})
        assert sampler.calls == 1

    @pytest.mark.asyncio
    async def test_an_edited_profile_model_misses(self, tmp_path: Path) -> None:
        edited = {**PROFILE, "model": "mock-b"}
        sampler = await _two_runs(tmp_path, {"p": PROFILE}, {"p": edited})
        assert sampler.calls == 2

    @pytest.mark.asyncio
    async def test_an_edited_profile_response_format_misses(
        self, tmp_path: Path
    ) -> None:
        sampler = await _two_runs(
            tmp_path,
            {"p": {**PROFILE, "response_format": "text"}},
            {"p": {**PROFILE, "response_format": "json"}},
        )
        assert sampler.calls == 2

    @pytest.mark.asyncio
    async def test_a_changed_agent_response_format_misses(self, tmp_path: Path) -> None:
        sampler = Sampler()
        for fmt in ("text", "json"):
            await run_memo(seat_ensemble(response_format=fmt), sampler, _memo(tmp_path))
        assert sampler.calls == 2

    @pytest.mark.asyncio
    async def test_a_profile_option_hidden_by_the_agents_own_options_misses(
        self, tmp_path: Path
    ) -> None:
        """The model factory merges the two option dicts key by key, so the
        profile's ``top_k`` still reaches the model when the agent sets
        ``seed``."""
        sampler = await _two_runs(
            tmp_path,
            {"p": {**PROFILE, "options": {"top_k": 40}}},
            {"p": {**PROFILE, "options": {"top_k": 1}}},
            options={"seed": 1},
        )
        assert sampler.calls == 2

    @pytest.mark.asyncio
    async def test_an_edited_fallback_profile_misses(self, tmp_path: Path) -> None:
        primary = {**PROFILE, "fallback_model_profile": "backup"}
        sampler = await _two_runs(
            tmp_path,
            {"p": primary, "backup": {"model": "mock-x", "provider": "mock"}},
            {"p": primary, "backup": {"model": "mock-y", "provider": "mock"}},
        )
        assert sampler.calls == 2

    @pytest.mark.asyncio
    async def test_an_edit_two_hops_down_a_chain_the_agent_also_names_misses(
        self, tmp_path: Path
    ) -> None:
        """The agent's own fallback is ``a``, which is also the first hop of
        the primary profile's chain p -> a -> b: the factory walks that
        chain from the start, so an edit to ``b`` changes what can answer."""

        def profiles(b_model: str) -> dict[str, dict[str, Any]]:
            return {
                "p": {**PROFILE, "fallback_model_profile": "a"},
                "a": {
                    "model": "mock-a2",
                    "provider": "mock",
                    "fallback_model_profile": "b",
                },
                "b": {"model": b_model, "provider": "mock"},
            }

        sampler = await _two_runs(
            tmp_path, profiles("mock-x"), profiles("mock-y"), fallback_model_profile="a"
        )
        assert sampler.calls == 2

    @pytest.mark.asyncio
    async def test_a_different_agent_fallback_of_the_same_contents_misses(
        self, tmp_path: Path
    ) -> None:
        backup = {"model": "mock-x", "provider": "mock"}
        profiles = {"p": PROFILE, "b1": backup, "b2": backup}
        project = write_profiles(tmp_path / "project", profiles)
        sampler = Sampler()
        for name in ("b1", "b2"):
            await run_memo(
                seat_ensemble(fallback_model_profile=name),
                sampler,
                _memo(tmp_path),
                project_dir=project,
            )
        assert sampler.calls == 2


class TestASubstitutedAnswer:
    @pytest.mark.asyncio
    async def test_the_flag_is_stored_and_replayed(self, tmp_path: Path) -> None:
        first = await run_memo(
            seat_ensemble(), Sampler(substituted=True), _memo(tmp_path)
        )
        second = await run_memo(seat_ensemble(), Sampler(), _memo(tmp_path))
        assert first["results"]["seat"]["model_substituted"] is True
        assert second["results"]["seat"]["model_substituted"] is True
        assert response_of(second) == response_of(first)


class TestAKeyThatCannotBeMade:
    @pytest.mark.asyncio
    async def test_the_node_runs_without_the_memo_and_is_logged_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(agent_dispatcher, "_warned_memo_keys", set())
        odd = {"nested": {1: "a", "b": 2}}
        sampler = Sampler()
        memo = _memo(tmp_path)
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                result = await run_memo(seat_ensemble(options=odd), sampler, memo)
                assert result["results"]["seat"]["status"] == "success"
        assert _files(memo) == []
        assert sampler.calls == 3
        warnings = [r for r in caplog.records if "memo key" in r.getMessage()]
        assert len(warnings) == 1
        assert warnings[0].exc_info is not None


class TestWhatMayBeStored:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("reply", ["", "  \n"])
    async def test_an_empty_or_missing_content_is_not_kept(
        self, tmp_path: Path, reply: str
    ) -> None:
        memo = _memo(tmp_path)
        first = await run_memo(seat_ensemble(), Sampler(reply=reply), memo)
        assert response_of(first) == reply
        assert _files(memo) == []
        sampler = Sampler()
        again = await run_memo(seat_ensemble(), sampler, memo)
        assert sampler.calls == 1
        assert response_of(again) == "sample-1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reply", ["None", "None of them"])
    async def test_the_word_none_is_a_real_answer_and_is_kept(
        self, tmp_path: Path, reply: str
    ) -> None:
        memo = _memo(tmp_path)
        await run_memo(seat_ensemble(), Sampler(reply=reply), memo)
        assert len(_files(memo)) == 1


class TestALengthLimitedPartial:
    @pytest.mark.asyncio
    async def test_it_is_not_kept(self, tmp_path: Path) -> None:
        memo = _memo(tmp_path)
        first = await run_memo(seat_ensemble(), Sampler(finish_reason="length"), memo)
        assert response_of(first) == "sample-1"
        assert _files(memo) == []
        sampler = Sampler()
        await run_memo(seat_ensemble(), sampler, memo)
        assert sampler.calls == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", [None, "stop", "something-new"])
    async def test_a_finished_or_unknown_reason_is_kept(
        self, tmp_path: Path, reason: str | None
    ) -> None:
        memo = _memo(tmp_path)
        await run_memo(seat_ensemble(), Sampler(finish_reason=reason), memo)
        assert len(_files(memo)) == 1


class TestUsageOnAHit:
    @pytest.mark.asyncio
    async def test_the_prompt_facts_are_shown_and_no_spend_is_counted(
        self, tmp_path: Path
    ) -> None:
        memo = _memo(tmp_path)
        first = await run_memo(seat_ensemble(), Sampler(), memo)
        second = await run_memo(seat_ensemble(), Sampler(), memo)
        seen = second["metadata"]["usage"]
        assert seen["agents"]["seat"]["prompt_eval_count"] == 123
        assert seen["agents"]["seat"]["eval_count"] == 7
        assert seen["agents"]["seat"]["memo_hit"] is True
        assert seen["totals"]["total_tokens"] == 0
        assert first["metadata"]["usage"]["totals"]["total_tokens"] == 10
        assert "memo_hit" not in first["metadata"]["usage"]["agents"]["seat"]


class TestTheRunThatLosesARace:
    @pytest.mark.asyncio
    async def test_it_returns_the_winner_and_keeps_its_own_usage(
        self, tmp_path: Path
    ) -> None:
        events: list[tuple[str, dict[str, Any]]] = []
        sampler = Sampler(delay=0.05)
        first, second = await run_together(
            seat_ensemble(), sampler, _memo(tmp_path), 2, events=events
        )
        assert sampler.calls == 2
        assert response_of(first) == response_of(second)
        for result in (first, second):
            usage = result["metadata"]["usage"]
            assert usage["totals"]["total_tokens"] == 10
            assert "memo_hit" not in usage["agents"]["seat"]
        assert not [d for k, d in events if d.get("memo_hit")]


class _HitSink(RecordingSink):
    def __init__(self) -> None:
        super().__init__()
        self.hits: list[tuple[str | int, ...]] = []
        self.order: list[tuple[str, tuple[str | int, ...]]] = []

    def memo_hit(self, path: tuple[str | int, ...]) -> None:
        self.hits.append(path)
        self.order.append(("memo_hit", path))

    def end(self, path: tuple[str | int, ...], elapsed_s: float, status: str) -> None:
        super().end(path, elapsed_s, status)
        self.order.append(("end", path))


class TestAHitInTheNodeTimes:
    @pytest.mark.asyncio
    async def test_the_sink_is_told_before_the_node_ends(self, tmp_path: Path) -> None:
        memo = _memo(tmp_path)
        first, second = _HitSink(), _HitSink()
        await run_memo(seat_ensemble(), Sampler(), memo, sink=first)
        await run_memo(seat_ensemble(), Sampler(), memo, sink=second)
        assert first.hits == []
        assert second.hits == [("seat",)]
        seat = [kind for kind, path in second.order if path == ("seat",)]
        assert seat == ["memo_hit", "end"]


class _BareSink:
    """A sink with only the two original methods."""

    def start(self, path: tuple[str | int, ...]) -> None:
        return None

    def end(self, path: tuple[str | int, ...], elapsed_s: float, status: str) -> None:
        return None


class TestASinkThatCannotTakeAHit:
    @pytest.mark.asyncio
    async def test_a_replayed_node_still_succeeds(self, tmp_path: Path) -> None:
        memo = _memo(tmp_path)
        await run_memo(seat_ensemble(), Sampler(), memo)
        second = await run_memo(seat_ensemble(), Sampler(), memo, sink=_BareSink())
        assert second["results"]["seat"]["status"] == "success"


class TestStoring:
    def test_the_file_is_flushed_to_disk_before_it_is_linked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        order: list[str] = []
        real_fsync, real_link = os.fsync, os.link

        def fsync(fd: int) -> None:
            order.append("fsync")
            real_fsync(fd)

        def link(src: Any, dst: Any) -> None:
            order.append("link")
            real_link(src, dst)

        monkeypatch.setattr(os, "fsync", fsync)
        monkeypatch.setattr(os, "link", link)
        _memo(tmp_path).store("k", MemoEntry("answer"))
        assert order == ["fsync", "link"]

    def test_a_corrupt_entry_is_replaced_and_what_was_written_is_returned(
        self, tmp_path: Path
    ) -> None:
        memo = _memo(tmp_path)
        memo.directory.mkdir()
        (memo.directory / "k.json").write_text("not json")
        assert memo.store("k", MemoEntry("fresh")) == MemoEntry("fresh")
        assert memo.lookup("k") == MemoEntry("fresh")

    def test_a_directory_that_cannot_take_links_is_logged_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def refuse(src: Any, dst: Any) -> None:
            raise OSError(errno.EPERM, "no hard links here")

        monkeypatch.setattr(os, "link", refuse)
        memo = _memo(tmp_path)
        with caplog.at_level(logging.WARNING):
            for key in ("a", "b", "c"):
                assert memo.store(key, MemoEntry("x")) == MemoEntry("x")
        assert len([r for r in caplog.records if "memo" in r.getMessage()]) == 1

    def test_a_directory_that_recovers_and_breaks_again_is_logged_again(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        real_link = os.link

        def refuse(src: Any, dst: Any) -> None:
            raise OSError(errno.EPERM, "no hard links here")

        memo = _memo(tmp_path)
        with caplog.at_level(logging.WARNING):
            monkeypatch.setattr(os, "link", refuse)
            memo.store("a", MemoEntry("x"))
            monkeypatch.setattr(os, "link", real_link)
            memo.store("b", MemoEntry("x"))
            monkeypatch.setattr(os, "link", refuse)
            memo.store("c", MemoEntry("x"))
        assert len([r for r in caplog.records if "memo" in r.getMessage()]) == 2
