#!/usr/bin/env python3
"""Robust boot of the Sentinel tape in asid-vice. The multi-stage tape load
occasionally JAMs the 6502 under warp (the container exits, closing the binmon socket),
so we retry the whole container launch until a connection survives long enough for the
game code to be resident (wait_for_load signature). Returns a connected
BinMon + the live ViceContainer; the caller closes both."""

import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from vice_driver import BinMon, DiskMount, ViceContainer

ROOT = os.path.abspath(os.path.join(HERE, ".."))
TAP = os.path.join(ROOT, "sentinel-gold.tap")

# signature bytes of the loaded game in RAM, used to detect that the multi-stage
# tape load has finished (the ROM routines we later call are resident). $35A4 holds
# `A5 0B 85` (play_landscape: LDA player_object / STA) once loaded.
SIG_ADDR = 0x35A4
SIG_BYTES = bytes([0xA5, 0x0B, 0x85])
_BOOT_ATTEMPTS = 4  # container relaunches offered before a load JAM is fatal


def wait_for_load(bm, log=print):
    """Poll RAM until the game is resident (SIG_BYTES present at SIG_ADDR).
    The tape load is multi-stage and its timing under warp varies; polling a
    signature is more reliable than a fixed sleep. Returns True if loaded."""
    deadline = time.time() + 80.0
    while time.time() < deadline:
        try:
            if bytes(bm.mem_get(SIG_ADDR, SIG_ADDR + 2)) == SIG_BYTES:
                log(f"  load complete (sig at ${SIG_ADDR:04x})")
                return True
        except Exception:
            pass
        time.sleep(2.0)  # sleep-ok: tape-loader poll interval, no game code resident
    return False


BOOT_VSF_NAME = "boot.vsf"


def save_boot_snapshot_if_missing(bm, renders, log=print):
    """Once the game has loaded to the title screen, save a reusable boot snapshot
    (``renders/boot.vsf``) via the VICE monitor IF one does not already exist. The
    file lives on the mounted /renders volume, which is gitignored (untracked).
    Returns the host path when a snapshot was written, else None (already present, or
    the save failed -- a boot snapshot is an optimisation, never fatal)."""
    host = os.path.join(renders, BOOT_VSF_NAME)
    if os.path.exists(host):
        return None
    log(f"[boot] no {BOOT_VSF_NAME}; saving boot snapshot -> {host}")
    try:
        bm.save_snapshot("/renders/" + BOOT_VSF_NAME)
        return host
    except Exception as e:
        log(f"[boot] boot snapshot save failed ({type(e).__name__}: {e})")
        return None


def tape_container(tap, renders, log, extra_args=()):
    """Mount the release and the shared snapshot and recording directory."""
    os.makedirs(renders, exist_ok=True)
    container = ViceContainer(
        autostart="/work/sentinel.tap",
        mounts=[
            DiskMount(tap, "/work/sentinel.tap", read_only=True),
            DiskMount(renders, "/renders", read_only=False),
        ],
        warp=True,
        silent=True,
        binmon_port=None,
        extra_args=list(extra_args),
    )
    ViceContainer.kill_stale(container.image, log)
    return container


def connect(container, log):
    """Connect over the container bridge or the published host port."""
    host = os.environ.get("BINMON_HOST") or container.bridge_ip(
        container.container_id, log
    )
    if host:
        port = container.container_binmon_port
    else:
        host, port = container.binmon_address()
    port = int(os.environ.get("BINMON_PORT", port))
    log(f"connecting to binmon at {host}:{port}")
    bm = BinMon(host, port)
    bm.connect(timeout=20.0, attempts=200, retry_delay=0.5)
    try:
        bm.exit()
    except Exception:
        bm.close()
        raise
    return bm


def boot_loaded(log=print, record_mount=None):
    """Launch the container and wait for the loaded game. Retries on a load JAM.
    record_mount: optional host dir to mount at /renders (for AVI / snapshots).
    Returns (container, bm). Raises RuntimeError if all attempts fail."""
    if not os.path.exists(TAP):
        raise FileNotFoundError(
            f"{TAP} missing: place the game tape image there (not distributed)"
        )
    renders = record_mount or os.path.join(ROOT, "renders")
    last = None
    for attempt in range(_BOOT_ATTEMPTS):
        container = tape_container(TAP, renders, log)
        bm = None
        try:
            container.start()
            bm = connect(container, log)
            log(f"[boot {attempt}] connected; waiting for tape load ...")
            if wait_for_load(bm, log):
                # loaded to the title screen: cache a reusable boot snapshot if absent.
                save_boot_snapshot_if_missing(bm, renders, log)
                return container, bm
            log(f"[boot {attempt}] load signature never appeared; retrying")
        except Exception as e:
            last = e
            log(f"[boot {attempt}] failed: {type(e).__name__}: {e}")
        if bm is not None:
            bm.close()
        try:
            container.stop()
        except Exception:
            pass
        time.sleep(2)  # sleep-ok: container relaunch backoff, no machine to poll
    raise RuntimeError(
        f"boot_loaded failed after {_BOOT_ATTEMPTS} attempts (last={last})"
    )
