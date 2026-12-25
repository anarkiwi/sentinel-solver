"""Landscape numbering and the live recording lifecycle."""

import os
import sys
from contextlib import nullcontext
from unittest.mock import Mock, call

import pytest
from vice_driver import BinMon
from vice_driver.binmon import BinmonError, BinmonTimeout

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


@pytest.mark.parametrize("digits,restored", [("0000", False), ("1442", True)])
def test_menu_keys_wait_for_the_game_scan_and_release(
    tmp_path, monkeypatch, digits, restored
):
    bm = Mock(spec=BinMon)
    snapshot = tmp_path / "menu.vsf"
    if restored:
        snapshot.touch()
    latch = iter((0x80, 0x80, 0))
    values = {
        core.boot.SIG_ADDR: core.boot.SIG_BYTES,
        core.CODE_REQUIRED: bytes([int(digits != "0000")]),
        core.A_ENERGY: b"\x0a",
        core.A_SLOT: b"\x3e",
    }

    def read(start, _end):
        if start == core.A_ACTION_LATCH:
            return bytes([next(latch)])
        return values[start]

    bm.mem_get.side_effect = read
    bm.registers_get.return_value = {3: core.KEY_ACCEPTED}
    bm.checkpoint_set.return_value.checknum = 7
    advance = Mock()
    monkeypatch.setattr(core.clock, "run_frames", advance)
    core.navigate(bm, digits, print, "/renders/menu.vsf", snapshot)
    presses = [] if restored else ["SPACE"]
    presses.extend([*digits, "RETURN"])
    if digits != "0000":
        presses.extend([*"00000000", "RETURN"])
    presses.append("SPACE")
    assert bm.keymatrix_set.call_args_list == [
        call([(*core.keys.lookup(name), down)]) for name in presses for down in (1, 0)
    ]
    for i, event in enumerate(bm.method_calls):
        if event[0] == "keymatrix_set" and event.args[0][0][2]:
            assert bm.method_calls[i - 2].args == (core.boot.MENU_SCAN,)
            assert bm.method_calls[i - 1] == call.checkpoint_toggle(7, True)
            assert bm.method_calls[i + 1] == call.wait_for_checkpoint(7, timeout=5.0)
    bm.checkpoint_set.assert_called_once_with(
        core.SCAN_EMPTY, core.KEY_ACCEPTED, stop_when_hit=True, enabled=False
    )
    bm.checkpoint_toggle.assert_called_with(7, False)
    assert advance.call_args_list == [call(bm, 1), call(bm, 1)]
    assert bm.auto_resume is False


def test_failed_menu_scan_releases_the_key():
    bm = Mock(spec=BinMon)
    bm.mem_get.return_value = core.boot.SIG_BYTES

    bm.registers_get.return_value = {3: core.SCAN_EMPTY}
    bm.wait_for_checkpoint.side_effect = [None, TimeoutError("no key accepted")]
    with pytest.raises(TimeoutError, match="no key accepted"):
        core.navigate(bm, "0000")
    assert bm.keymatrix_set.call_args_list == [
        call([(*core.keys.lookup("SPACE"), down)]) for down in (1, 1, 0)
    ]


def test_empty_menu_scan_presses_again():
    bm = Mock(spec=BinMon)
    bm.mem_get.return_value = core.boot.SIG_BYTES
    bm.registers_get.side_effect = [{3: core.SCAN_EMPTY}, {3: core.KEY_ACCEPTED}]
    bm.run_until_pc.side_effect = [None, None, RuntimeError("past the title")]
    with pytest.raises(RuntimeError, match="past the title"):
        core.navigate(bm, "0000")
    assert bm.wait_for_checkpoint.call_count == 2
    assert bm.keymatrix_set.call_args_list == [
        call([(*core.keys.lookup("SPACE"), down)]) for down in (1, 1, 0)
    ]


def test_invalid_load_stops_before_typing():
    bm = Mock(spec=BinMon)
    bm.mem_get.return_value = bytes(3)
    with pytest.raises(RuntimeError, match="without resident game"):
        core.navigate(bm, "0042")
    bm.keymatrix_set.assert_not_called()


def test_empty_preview_stops_before_dismissal():
    bm, tap = Mock(spec=BinMon), Mock()
    bm.mem_get.return_value = b"\xc0"
    with pytest.raises(RuntimeError, match="generation never installed"):
        core._enter_play(bm, tap, print)
    tap.assert_not_called()


def test_live_image_is_one_halted_read_of_the_address_space():
    mem = bytes(range(256)) * 256
    resumed = []
    bm = BinMon()
    bm.mem_get = lambda start, end: (
        resumed.append(bm.auto_resume) or mem[start : end + 1]
    )
    assert core.live_image(bm) == mem
    assert resumed == [False] and bm.auto_resume


@pytest.mark.parametrize(
    "error, probed",
    [
        (BinmonTimeout("no response from the emulator"), 0),
        (ConnectionResetError("reset"), 0),
        (BinmonError("socket closed by emulator"), 2),
    ],
)
def test_robust_reconnects_and_retries_a_dropped_connection(error, probed):
    bm = Mock(spec=BinMon)
    bm.ping.side_effect = BinmonError("socket closed by emulator")
    op = Mock(side_effect=[error, error, "done"])
    log = Mock()
    assert core.robust(bm, log, op) == "done"
    assert op.call_count == 3
    assert bm.connect.call_count == 2
    assert bm.ping.call_count == probed


def test_robust_raises_a_command_error_at_once():
    bm = Mock(spec=BinMon)
    op = Mock(side_effect=BinmonError("opcode 0x42 returned err 0x80"))
    with pytest.raises(BinmonError, match="err 0x80"):
        core.robust(bm, Mock(), op)
    op.assert_called_once()
    bm.ping.assert_called_once()
    bm.connect.assert_not_called()


def test_robust_gives_up_on_a_connection_that_stays_dropped():
    bm = Mock(spec=BinMon)
    op = Mock(side_effect=BinmonTimeout("no response from the emulator"))
    with pytest.raises(BinmonTimeout):
        core.robust(bm, Mock(), op)
    assert op.call_count == 5
    assert bm.connect.call_count == 4
