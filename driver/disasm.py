#!/usr/bin/env python3
"""Disassemble ranges of the game's in-play image (jennings' NMOS decoder).

``python -m driver.disasm 1214 1236 127c 1310 [--landscape N]``: each pair of hex
addresses is a range, listed as the CPU sees memory once landscape ``N`` is in play.
"""

import argparse

from jennings.devices.mpu6502 import MPU

from sentinel import emu

# addressing mode -> (operand bytes, operand text format)
_MODES = {
    "imp": (0, ""),
    "acc": (0, " A"),
    "imm": (1, " #${:02x}"),
    "zpg": (1, " ${:02x}"),
    "zpx": (1, " ${:02x},X"),
    "zpy": (1, " ${:02x},Y"),
    "abs": (2, " ${:04x}"),
    "abx": (2, " ${:04x},X"),
    "aby": (2, " ${:04x},Y"),
    "ind": (2, " (${:04x})"),
    "inx": (1, " (${:02x},X)"),
    "iny": (1, " (${:02x}),Y"),
    "rel": (1, " ${:04x}"),
}


def instruction_at(ram, pc):
    """``(length, text)`` of the instruction at ``pc``; a branch shows its target."""
    mnemonic, mode = MPU.disassemble[ram[pc]]
    size, fmt = _MODES[mode]
    operand = int.from_bytes(ram[pc + 1 : pc + 1 + size], "little")
    if mode == "rel":
        operand = (pc + 2 + (operand - 256 if operand > 127 else operand)) & 0xFFFF
    return size + 1, mnemonic + fmt.format(operand)


def listing(ram, start, end):
    """``[(address, text)]`` of the instructions from ``start`` up to ``end``."""
    out, pc = [], start
    while pc < end:
        n, text = instruction_at(ram, pc)
        out.append((pc, text))
        pc += n
    return out


def main(argv=None):
    """Print each range given as hex address pairs."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bounds", nargs="+", type=lambda s: int(s, 16))
    ap.add_argument("--landscape", type=int, default=0)
    args = ap.parse_args(argv)
    if len(args.bounds) % 2:
        ap.error("addresses come in start/end pairs")
    ram = bytes(emu.enter(args.landscape).ram)
    pairs = zip(args.bounds[::2], args.bounds[1::2])
    for start, end in pairs:
        for pc, text in listing(ram, start, end):
            print(f"{pc:04X}  {text}")
        print()


if __name__ == "__main__":
    main()
