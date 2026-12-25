#!/usr/bin/env python3
"""The foundation Sentinel game driver: boot/entry/recording plumbing and live reads.

:func:`navigate` drives the real title menu into a landscape; :func:`boot_and_play` owns
the container/AVI lifecycle and hands a :class:`GameSession` to a play loop, which plays
:mod:`driver.kbd_prog` programs built on the :mod:`driver.kbd_aim` key primitives.
"""

from contextlib import closing
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from vice_driver import keys, wait_for_state
from vice_driver.binmon import BinmonError
from sentinel import memmap as mm
from driver import boot, clock, crt as crt_mod
from driver import sentinel_state as gs

# ---- live RAM addresses (the ROM's object-array + sights layout) -------------
A_SLOT = mm.PLAYER_OBJECT  # 0x000B
A_ENERGY = mm.PLAYER_ENERGY  # 0x0C0A, 6-bit
A_ACTION_LATCH = 0x0CE4  # bit7 set mid-pan / queued-wrap (reject transient probes)

MONITOR_DROP = (TimeoutError, OSError, ConnectionError)  # dropped-socket signatures
SCAN_EMPTY = 0x8D6A  # No key detected in this matrix pass.
KEY_ACCEPTED = 0x8D6C  # Matrix scan found a pressed key.
DIGIT_INPUT = 0x32E9
LANDSCAPE_SELECTED = 0x104D
CODE_REQUIRED = 0x0C52
PREVIEW_INPUT = 0x3572
PLAY_LOOP = 0x363D


# monitor resilience + full-image reads (shared by the entry nav and plan runner)
def reconnect(bm, log=print):
    """Re-open a dropped monitor socket (a warp/AVI stall can close it mid-op)."""
    try:
        bm.close()
    except Exception:
        pass
    bm.connect(timeout=20.0, attempts=200, retry_delay=0.5)
    try:
        bm.exit()
    except Exception:
        pass
    log("   (reconnected monitor socket)")


def dropped(bm, error):
    """Whether ``error`` is the monitor connection failing: a timeout or a socket error,
    or a monitor that no longer answers. An error the emulator answered with is neither.
    """
    if isinstance(error, MONITOR_DROP):
        return True
    try:
        bm.ping()
    except (BinmonError,) + MONITOR_DROP:
        return True
    return False


def robust(bm, log, fn):
    """Run a monitor op, reconnecting + retrying on a dropped socket. An error of the
    command itself is raised at once."""
    for _ in range(4):
        try:
            return fn()
        except (BinmonError,) + MONITOR_DROP as e:
            if not dropped(bm, e):
                raise
            log(f"   monitor op dropped ({type(e).__name__}); reconnecting")
            reconnect(bm, log)
    return fn()


def live_image(bm):
    """The whole address space the simulator (``State``/``Game``) is defined over:
    the ROM's enemy update reads tables such as ROTATION_SPEED_TABLE ($9D37) above the
    play region.  Read halted, so the machine the caller reads next is the one imaged.
    """
    with bm.halted():
        return bytearray(bm.mem_get(0x0000, 0xFFFF))


# landscape entry: the code gate ($14DC-$14F2) jumps on validation, so patch it (see navigate)
CODE_ENTRY_SNAP = "vice_code_entry.vsf"  # under the mounted /renders volume

# secret-code-check patches (accept any code)
CODE_PATCHES = [
    (0x14DF, bytes([0xA9, 0x1E])),
    (0x2565, bytes([0xEA, 0xEA])),
    (0x2570, bytes([0xEA, 0xEA])),
]


def landscape_from_digits(typed_digits):
    """The packed-BCD landscape word the typed 4-digit number seeds the PRNG with.

    seed_prnd_from_landscape_number ($33ED) stores $0C7B <- seed & $FF, $0C7C <- seed >> 8
    (:meth:`sentinel.prng.Prnd.seeded`); decimal digits equal hex nibbles, so the seed is
    the code parsed as hex: "0042" -> 0x0042. Inverse of ``f"{landscape:04x}"``."""
    return int(typed_digits, 16)


def navigate(bm, typed_digits, log=print, snapshot_container=None, snapshot_host=None):
    """Boot to LANDSCAPE NUMBER, patch the code-checks, type digits and a dummy code, play.

    The secret-code gate cannot be bypassed, so its three check sites accept any code. An
    existing snapshot_host is restored instead of the tape boot; otherwise one is saved at the
    code-entry screen after the patches (landscape-agnostic: digits are typed after restore).
    """

    def tap(name):
        """Hold a menu key until the game acknowledges it, retrying only empty scans."""
        row, col = keys.lookup(name)
        bm.run_until_pc(boot.MENU_SCAN, timeout=20.0)

        def scan():
            bm.keymatrix_set([(row, col, 1)])
            bm.wait_for_checkpoint(scan_end, timeout=5.0)

        try:
            bm.checkpoint_toggle(scan_end, True)
            scan()
            wait_for_state(
                bm,
                lambda: bm.registers_get()[3],
                lambda pc: pc == KEY_ACCEPTED,
                advance=scan,
            )
        finally:
            bm.keymatrix_set([(row, col, 0)])
            bm.checkpoint_toggle(scan_end, False)

    def enter_number(digits):
        for digit in digits:
            tap(digit)
        tap("RETURN")

    bm.auto_resume = False
    restored = False
    if snapshot_container and snapshot_host and os.path.exists(snapshot_host):
        try:
            log(f"restoring VICE snapshot {snapshot_host} (skipping tape boot)")
            robust(bm, log, lambda: bm.load_snapshot(snapshot_container))
            restored = True
        except Exception as e:
            log(f"  snapshot restore failed ({e}); falling back to full boot")

    scan_end = bm.checkpoint_set(
        SCAN_EMPTY, KEY_ACCEPTED, stop_when_hit=True, enabled=False
    ).checknum
    if not restored:
        log("booting + loading (warp)...")
        if not boot.wait_for_load(bm, log):
            raise RuntimeError("title scan reached without resident game")
        tap("SPACE")
        bm.run_until_pc(DIGIT_INPUT, timeout=20.0)
        log("patching secret-code checks ($14DF/$2565/$2570)")
        for addr, data in CODE_PATCHES:
            robust(bm, log, lambda a=addr, d=data: bm.mem_set(a, d))
        if snapshot_container and snapshot_host:
            log(f"saving VICE snapshot -> {snapshot_host} (reuse to skip next boot)")
            try:
                robust(bm, log, lambda: bm.save_snapshot(snapshot_container))
            except Exception as e:
                log(f"  snapshot save failed ({e}); continuing without it")
    log(f"typing landscape digits {typed_digits!r}")
    enter_number(typed_digits)
    bm.run_until_pc(LANDSCAPE_SELECTED, timeout=20.0)
    if bm.mem_get(CODE_REQUIRED, CODE_REQUIRED)[0]:
        enter_number("00000000")
    _enter_play(bm, tap, log)


def _enter_play(bm, tap, log):
    """Dismiss the rendered preview and stop at the first playable raster marker."""
    bm.run_until_pc(PREVIEW_INPUT, timeout=80.0)
    if not bm.mem_get(A_ENERGY, A_ENERGY)[0] & 0x3F:
        raise RuntimeError("landscape entry: generation never installed a player")
    log(f"  landscape generated (player slot {bm.mem_get(A_SLOT, A_SLOT)[0]})")
    tap("SPACE")
    bm.run_until_pc(PLAY_LOOP, timeout=80.0)
    bm.run_until_pc(clock.FRAME_PC, timeout=5.0)
    wait_for_state(
        bm,
        lambda: bm.mem_get(A_ACTION_LATCH, A_ACTION_LATCH)[0],
        lambda latch: not latch & 0x80,
        advance=lambda: clock.run_frames(bm, 1),
    )
    log("  in play loop ($0CE4 bit7 released)")


class GameSession:
    """A booted, in-play asid-vice game handed to the plan runner: the live BinMon,
    the entered landscape, the entry-match check, the record start time and the AVI
    host path. Constructed by :func:`boot_and_play`; the runner builds its own
    ``Executor``/``KbdDriver`` on ``bm``."""

    def __init__(self, bm, landscape, t_start, entry_match, state0, video_host):
        self.bm = bm
        self.landscape = landscape
        self.t_start = t_start
        self.entry_match = entry_match
        self.state0 = state0
        self.video_host = video_host


def boot_and_play(
    tap, renders_host, typed_digits, video_name, log, play_fn, result, crt=False
):
    """Boot asid-vice into ``typed_digits``' landscape, optionally record, and run ``play_fn``.

    Owns container lifecycle, boot retries, binmon connect (bridge IP), menu navigation with
    the cached snapshot, the in-play check and video start/stop (``crt``: VICE's
    CRT-filtered frames at 720p, :mod:`driver.crt`, for the AVI). ``result`` accumulates
    ``play_fn(session)``'s output; a mid-run drop after real actions is returned, not retried.
    """
    if not os.path.exists(tap):
        raise FileNotFoundError(
            f"{tap} missing: place the game tape image there (not distributed)"
        )
    landscape = landscape_from_digits(typed_digits)
    log(f"LIVE replanning mode: landscape {landscape}")
    os.makedirs(renders_host, exist_ok=True)
    if crt:
        video_name = os.path.splitext(video_name)[0] + "_crt.mp4"
    video_host = os.path.join(renders_host, video_name)
    result.setdefault("video", video_host)
    if os.path.exists(video_host):
        try:
            os.remove(video_host)
        except OSError:
            pass

    boot_tries = 8
    for boot_try in range(boot_tries):
        container = boot.tape_container(
            tap, renders_host, log, crt_mod.ARGS if crt else ()
        )
        t_start = time.time()
        try:
            with container, closing(boot.connect(container, log)) as bm:
                # navigate restores or saves the code-entry snapshot on the /renders volume
                navigate(
                    bm,
                    typed_digits,
                    log,
                    snapshot_container="/renders/" + CODE_ENTRY_SNAP,
                    snapshot_host=os.path.join(renders_host, CODE_ENTRY_SNAP),
                )
                bm.auto_resume = False  # in play: reads must not EXIT, or observing the machine advances it by host-timed frames; the world moves only in deliberate run windows
                st = gs.read_game_state(gs.ViceSource(bm))
                if st.player is None:
                    log(f"boot try {boot_try}: not in play (no player); restart")
                    continue
                entry_match = gs.verify_entry(bm, landscape, log)

                record = os.environ.get("NO_RECORD") != "1"
                if record:
                    log(f"-- starting AVI recording -> {video_host} --")
                    try:
                        if crt:
                            bm.video_record_rendered(f"/renders/{video_name}")
                        else:
                            bm.video_record(f"/renders/{video_name}")
                    except Exception as e:
                        log(f"  video_record failed: {e}")
                else:
                    log("-- NO_RECORD=1: skipping AVI (warp stays on) --")

                session = GameSession(
                    bm, landscape, t_start, entry_match, st, video_host
                )
                # finalize the AVI even on a raise: teardown mid-write leaves no frame index
                try:
                    play_fn(session)
                finally:
                    log("-- stopping AVI recording (finalize) --")
                    try:
                        if record:
                            bm.video_stop()
                    except Exception as e:
                        log(f"  video_stop failed: {e}")
                    result["wall_seconds"] = round(time.time() - t_start, 1)
            return result
        except Exception as e:
            import traceback

            log(f"boot try {boot_try}: container/boot error: {type(e).__name__}: {e}")
            if boot_try == 0:
                traceback.print_exc()
            if result.get("actions") or result.get("trace"):
                result["divergence"] = result.get("divergence") or f"mid-run drop: {e}"
                return result
    result["divergence"] = f"could not boot into play after {boot_tries} tries"
    return result


def validate_avi(path):
    """Sanity-check a recorded AVI: RIFF/AVI header + at least one video frame in the
    'movi' list. Returns (ok, size_bytes, n_frames, message)."""
    import struct

    if not os.path.exists(path):
        return False, 0, 0, "missing"
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        data = f.read()
    if data[0:4] != b"RIFF" or data[8:12] != b"AVI ":
        return False, size, 0, "not RIFF/AVI"
    movi = data.find(b"movi")
    if movi == -1:
        return False, size, 0, "no movi list"
    n, p = 0, movi + 4
    while p + 8 <= len(data):
        cid = data[p : p + 4]
        sz = struct.unpack("<I", data[p + 4 : p + 8])[0]
        if cid == b"idx1":
            break
        if cid[2:4] in (b"dc", b"db"):
            n += 1
        p += 8 + sz + (sz & 1)
    return n > 0, size, n, "ok" if n > 0 else "no frames"
