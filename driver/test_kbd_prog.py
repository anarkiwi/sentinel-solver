"""Driver programs: the native backend equals the BinMon interpreter, and each compiled
keyboard primitive and step segment equals the interactive driver on the emulated game.
"""

import hashlib

import pytest
from vagrant_moses import Machine, memmap as vmm
from vice_driver.binmon import BinmonError

from driver import clock, kbd_prog, prog, prog_trace
from driver.emu import EmuMon
from driver.kbd_aim import KbdDriver
from driver.kbd_prog import Compiler
from sentinel import memmap as mm
from sentinel.views import _Views
from sentinel.state import State

oracle = pytest.mark.oracle
BUDGET = kbd_prog.budget(1, 0)
LOOP = bytes([0x78, 0xEE, 0x00, 0xC0, 0x4C, 0x30, 0x96])  # SEI; INC $C000; JMP $9630


def _quiet(_msg):
    pass


def _toy(loop=LOOP):
    """A monitor on a bare machine running ``loop`` through the frame marker $9630."""
    m = Machine(backend="native")
    m.ram[clock.FRAME_PC - 1 : clock.FRAME_PC - 1 + len(loop)] = loop
    m.reset(clock.FRAME_PC - 1)
    bm = EmuMon(m)
    clock.frames(bm)
    return bm


def _machine(bm):
    m = bm.m
    regs = (m.mpu.a, m.mpu.x, m.mpu.y, m.mpu.pc, m.mpu.sp, m.mpu.p)
    return hashlib.blake2b(bytes(m.ram)).digest(), m.cycle, regs, bytes(m.keymatrix)


def _state(bm):
    """Everything a later step depends on: machine, monitor and frame count."""
    return _machine(bm), bm.execution_state(), clock.frames(bm)


def _both(bm, p):
    """``(native, interpreted)`` outcomes and end states of ``p`` from ``bm``."""
    a, b = bm.clone(), bm.clone()
    return (prog.execute(a, p), _state(a)), (prog.interpret(b, p), _state(b))


def test_branch_in_matches_set_membership():
    for values in ([], [0], [255], [3, 4, 5, 9, 200, 201], list(range(0, 256, 3))):
        c = Compiler()
        p = c.p
        with p.regs(1) as (r,):
            for v in range(256):
                yes, end = p.new(2)
                p.mov(r, v)
                c.branch_in(r, values, yes)
                p.rec(0).jmp(end).label(yes).rec(1).label(end)
        got = prog.interpret(_toy(), p).outputs
        assert got == tuple(int(v in values) for v in range(256))


@pytest.fixture(scope="module")
def session():
    from driver.play_player import (
        emu_session,
    )  # pylint: disable=import-outside-toplevel

    return emu_session(0, _quiet)


def _key(view):
    return (view["h_angle"], view["v_angle"], *map(int, view["cursor"]))


def _target(bm):
    st = State.from_mem(bytes(bm.mem_get(0, 0xFFFF)))
    views = _Views(st)
    for slot in st.occupied_slots():
        tile = tuple(st.tile_of(slot))
        view = views.get(tile, band=True)
        if st.obj_type[slot] == mm.T_TREE and view is not None:
            return tile, view
    raise AssertionError("no tree in view")


@oracle
def test_a_move_program_reports_the_facts_a_search_needs(session):
    _tile, view = _target(session.bm)
    key = _key(view)
    st0 = State.from_mem(bytes(session.bm.mem_get(0, 0xFFFF)))
    outs, twins = prog.forks(
        session.bm,
        [
            kbd_prog.compile_move("absorb", key),
            kbd_prog.compile_move("wait", None, 0, 50),
        ],
    )
    for o, twin in zip(outs, twins):
        facts = kbd_prog.move_facts(o)
        st = State.from_mem(bytes(twin.mem_get(0, 0xFFFF)))
        assert facts == {
            "status": prog.HALT_OK,
            "energy": st.energy,
            "slot": st.player,
            "z": st.obj_z_height[st.player],
            "z_frac": st.obj_z_frac[st.player],
            "enemies": len(
                [s for s in st.occupied_slots() if st.obj_type[s] in mm.ENEMY_TYPES]
            ),
            "alive": int(
                not st.mem[mm.PLAYER_DIED_BY_DRAINING] & 0x80
                and not st.mem[mm.PLAYER_NOT_ACTED] & 0x80
            ),
            "won": 0,
            "frames": o.frames,
            "seen": st.mem[mm.EXPOSURE_BAR] >> 6,
            "away": (st.player_xy()[0] ^ st.platform_xy[0])
            | (st.player_xy()[1] ^ st.platform_xy[1]),
        }
    assert kbd_prog.move_facts(outs[0])["energy"] == st0.energy + 1
    assert kbd_prog.move_facts(outs[1])["frames"] == 50


@oracle
def test_a_hop_move_lands_the_body_on_its_robot(session):
    st = State.from_mem(bytes(session.bm.mem_get(0, 0xFFFF)))
    taken = {tuple(st.tile_of(s)) for s in st.occupied_slots()}
    tile, view = next((t, v) for t, v in _Views(st).primary().items() if t not in taken)
    (o,), (twin,) = prog.forks(session.bm, [kbd_prog.compile_move("hop", _key(view))])
    facts = kbd_prog.move_facts(o)
    after = State.from_mem(bytes(twin.mem_get(0, 0xFFFF)))
    assert facts["status"] == prog.HALT_OK and facts["slot"] != st.player
    assert tuple(after.tile_of(facts["slot"])) == tile and facts["alive"]
    assert facts["energy"] == st.energy - mm.ENERGY_IN_OBJECTS[mm.T_ROBOT]


REDRAW = bytes.fromhex(
    "78a9808de40ca20fa00088d0fdcad0f8"  # SEI; $0CE4 = $80; ~19k cycles of delay
    "a9008de40ca201a00088d0fdcad0f84c1fc1"  # $0CE4 = 0; ~1k cycles; JMP *
)
REDRAW_AT, CLEARED, TARGET = 0xC100, 0xC115, 0xC11F


def _redraw():
    """A monitor on a bare machine plotting (``$0CE4`` bit7) for a while, then idling a
    little before reaching :data:`TARGET`; and a window shorter than the plot."""
    m = Machine(backend="native")
    m.ram[REDRAW_AT : REDRAW_AT + len(REDRAW)] = REDRAW
    m.reset(REDRAW_AT)
    bm, probe = EmuMon(m), EmuMon(m.clone())
    t0 = probe.m.cycle
    probe.run_until_pc(CLEARED, timeout=1.0)
    cleared = probe.m.cycle - t0
    probe.run_until_pc(TARGET, timeout=1.0)
    window = (cleared + probe.m.cycle - t0) / 4 / vmm.PAL.clock_hz
    return bm, window


@pytest.mark.parametrize("target", [TARGET, 0x1234])
def test_a_redraw_longer_than_a_window_delays_the_wait_and_only_a_hang_raises(target):
    bm, window = _redraw()
    c = Compiler()
    c.run_past_redraw(target, window)
    c.p.halt(prog.HALT_OK)
    (no, ns), (io, is_) = _both(bm, c.p)
    assert no == io and ns == is_
    assert no.code == (prog.HALT_OK if target == TARGET else prog.HALT_RAISE)
    kbd = KbdDriver(bm.clone(), _quiet)
    if target == TARGET:
        assert kbd._run_past_redraw(target, window)
    else:
        with pytest.raises(BinmonError):
            kbd._run_past_redraw(target, window)


def test_two_outcomes_part_at_their_first_differing_record():
    def outcome(*outs):
        return prog.Outcome("halt", prog.HALT_OK, 0, outs)

    a = outcome(kbd_prog.T_NOW, 5, 1, 2, kbd_prog.T_PASS, 0, kbd_prog.T_VAL, 3, 9)
    b = outcome(kbd_prog.T_NOW, 5, 1, 2, kbd_prog.T_PASS, 0, kbd_prog.T_VAL, 3, 8)
    assert kbd_prog.records(a) == [(3, 5, 1, 2), (4, 0), (5, 3, 9)]
    parted = kbd_prog.first_difference(a, b, context=1)
    assert parted == {"at": 2, "a": [(4, 0), (5, 3, 9)], "b": [(4, 0), (5, 3, 8)]}
    assert kbd_prog.first_difference(a, a) is None
    assert kbd_prog.first_difference(a, outcome(kbd_prog.T_PASS, 0))["at"] == 0
    assert kbd_prog.first_difference(a, outcome(*a.outputs[:6]))["at"] == 2


@oracle
def test_a_pan_begun_inside_a_pass_takes_one_notch_like_the_interactive_driver(session):
    """A key pressed after the pass began ($363D) moves on that pass's own pan call."""
    inside = session.bm.clone()
    inside.run_until_pc(0x1289, timeout=1.0)  # update_game idling, past $363D
    me = State.from_mem(bytes(inside.mem_get(0, 0xFFFF))).player
    h = inside.mem_get(mm.OBJECTS_H_ANGLE + me, mm.OBJECTS_H_ANGLE + me)[0]
    c = Compiler()
    with c.p.regs(1) as (res,):
        c.coarse_h((h + 8) & 0xFF, res)
        c.p.out(res)
    c.p.halt(prog.HALT_OK)
    out, _rows, events = prog_trace.trace(inside, c.p, pcs=(0x365A,))
    assert out.outputs[-1] == kbd_prog.OK and len(events) == 1
    compiled = inside.clone()
    prog.execute(compiled, c.p)
    reference = inside.clone()
    assert KbdDriver(reference, _quiet, quantized=True).coarse_h(h + 8) == "ok"
    for bm in (compiled, reference):
        assert (
            bm.mem_get(mm.OBJECTS_H_ANGLE + me, mm.OBJECTS_H_ANGLE + me)[0]
            == (h + 8) & 0xFF
        )


@pytest.mark.parametrize("busy", [True, False])
def test_probe_only_waits_for_a_gated_scan_during_redraw(busy, monkeypatch):
    bm, _ = _redraw()
    bm.run_until_pc(REDRAW_AT + 6 if busy else CLEARED, timeout=1.0)
    monkeypatch.setattr(KbdDriver, "PC_IRQ_SCAN", TARGET)
    c = Compiler()
    c.probe_settle()
    (native, ns), (interpreted, state) = _both(bm, c.p)
    assert native == interpreted and ns == state
    assert native.code == prog.HALT_OK
    assert ns[0][2][3] == (TARGET if busy else CLEARED)
