"""Read-only ROM fixtures and isolated copies of generated boards."""

from functools import cache
import json

from sentinel import landscape, memmap
from sentinel.state import State


def rebuild_state(regions):
    """A :class:`State` over a zeroed RAM image with each ``(addr, hex)`` region laid in."""
    mem = bytearray(memmap.MEM_SIZE)
    for addr, hx in regions:
        blob = bytes.fromhex(hx)
        mem[addr : addr + len(blob)] = blob
    return State(mem)


def per_view(views, record):
    """``{'ls,h,v': record(ls, h, v)}`` over ``views``, the golden fixtures' key shape."""
    return {f"{ls},{h},{v}": record(ls, h, v) for ls, h, v in views}


@cache
def load(path):
    """Shared, read-only records from a committed fixture."""
    with open(path) as handle:
        return json.load(handle)


@cache
def _image(seed):
    return bytes(landscape.generate(seed).mem)


def board(seed):
    """Fresh state for a raw ROM seed."""
    return State(bytearray(_image(seed)))
