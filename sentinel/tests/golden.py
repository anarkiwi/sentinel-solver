"""Golden fixtures written atomically, so a concurrent xdist reader never sees half a file."""

import json
import os
import tempfile

from sentinel.state import State


def rebuild_state(regions):
    """A :class:`State` over a zeroed 64 KB image with each ``(addr, hex)`` region laid in."""
    mem = bytearray(0x10000)
    for addr, hx in regions:
        blob = bytes.fromhex(hx)
        mem[addr : addr + len(blob)] = blob
    return State(mem)


def per_view(views, record):
    """``{'ls,h,v': record(ls, h, v)}`` over ``views``, the golden fixtures' key shape."""
    return {f"{ls},{h},{v}": record(ls, h, v) for ls, h, v in views}


def dump(path, data):
    """Write ``data`` as compact sorted JSON to ``path`` by rename; nothing is left on failure."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, separators=(",", ":"), sort_keys=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
