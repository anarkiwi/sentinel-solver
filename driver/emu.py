"""The in-process VICE monitor configured for The Sentinel."""

from vagrant_moses import monitor

from driver.clock import FRAME_PC

cycles = monitor.cycles


class EmuMon(monitor.EmuMon):
    """Track the game's frame marker across interpreted and native execution."""

    def __init__(self, machine):
        super().__init__(machine, marker=FRAME_PC)
