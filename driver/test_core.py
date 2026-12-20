"""Landscape numbering and the live recording lifecycle."""

import os
import sys
from contextlib import nullcontext
from unittest.mock import Mock, call

import pytest
from vice_driver import BinMon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from driver import core  # noqa: E402


def test_landscape_from_digits_inverts_enter_landscape():
    """The seed is the whole packed-BCD code, not just its low byte: the PRNG is
    seeded from both bytes ($0C7B/$0C7C), so dropping the leading pair selects a
    different landscape for any code above 0099."""
    for seed in (0x0000, 0x0042, 0x0335, 0x2024, 0x9999):
        assert core.landscape_from_digits(f"{seed:04x}") == seed


def test_landscape_from_digits_matches_prng_seed_bytes():
    from sentinel import prng

    seed = core.landscape_from_digits("0335")
    assert prng.Prng.seeded(seed).s[:2] == [0x35, 0x03]


@pytest.mark.parametrize("crt", [False, True])
def test_play_finalizes_video_before_closing_the_monitor(
    tmp_path, monkeypatch, new_game, crt
):
    tape = tmp_path / "game.tap"
    tape.touch()
    mem = new_game(42).state.mem
    bm = Mock(spec=BinMon)
    bm.mem_get.side_effect = lambda start, end: mem[start : end + 1]
    monkeypatch.delenv("NO_RECORD", raising=False)
    monkeypatch.setattr(core.boot, "tape_container", lambda *_: nullcontext())
    monkeypatch.setattr(core.boot, "connect", lambda *_: bm)
    monkeypatch.setattr(core, "navigate", Mock())
    monkeypatch.setattr(core.time, "sleep", Mock())
    played = Mock()
    result = core.boot_and_play(
        tape, tmp_path, "0042", "game.avi", print, played, {}, crt=crt
    )
    played.assert_called_once()
    session = played.call_args.args[0]
    matched, total = session.entry_match
    assert matched == total > 0
    filename = "game_crt.mp4" if crt else "game.avi"
    assert session.video_host == result["video"] == str(tmp_path / filename)
    start = call.video_record_rendered if crt else call.video_record
    assert bm.method_calls[-3:] == [
        start("/renders/" + filename),
        call.video_stop(),
        call.close(),
    ]
