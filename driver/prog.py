"""Bind vagrant-moses programs to the game's raster interrupt."""

from vagrant_moses import driver
from driver import clock

_runtime = driver.Driver(clock.raster)
execute = _runtime.execute
interpret = _runtime.interpret
forks = _runtime.forks
wait = _runtime.wait
WATCH = _runtime.watch
STATS = _runtime.stats

HALT_OK = driver.HALT_OK
HALT_RAISE = driver.HALT_RAISE
HALT_FALLBACK = driver.HALT_FALLBACK
GUARD = driver.GUARD
SCRATCH = driver.SCRATCH
Outcome = driver.Outcome


class Prog(driver.Prog):
    """Count frames at the game's interrupt handler."""

    def __init__(self, budget):
        super().__init__(budget, marker=clock.FRAME_PC)
