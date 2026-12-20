"""Instruction budgets and execute breakpoints on a ROM-free subroutine."""

import pytest

from sentinel.tests import oracle


@pytest.mark.parametrize(
    "limit,stop,steps", [(0, None, 0), (2, None, 2), (3, 0x1001, 1), (4, None, 3)]
)
def test_call_stops_at_the_first_boundary(limit, stop, steps):
    cpu, mem, _ = oracle.wrap_image(bytes(0x10000))
    mem[0x1000:0x1003] = bytes([0xE8, 0xE8, 0x60])  # INX, INX, RTS
    assert oracle.call(cpu, mem, 0x1000, maxins=limit, stop_pc=stop) == steps
    assert cpu.x == min(steps, 2)
    assert cpu.pc == (oracle.RET if steps == 3 else 0x1000 + steps)
