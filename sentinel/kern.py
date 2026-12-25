"""One scalar source, two compile targets.

A ``@spec`` function is the single definition of a bit-exact kernel: a
:func:`gateburner.kernels.source`, compiled in place for the CPU and recompiled for CUDA by
the ``grid`` kernels that call it.  Only the launch layer (:mod:`sentinel.kern_cuda` and the
``prange`` loops of the callers) differs per target, so no second implementation can drift.
The subset a spec may use is enforced by ``sentinel/tests/test_kern.py``.
"""

import functools
import importlib.util
import os

import numpy as np
from gateburner import kernels

BACKENDS = ("cpu", "cuda")
spec = kernels.source


def specs(module=None):
    """This package's registered ``{module.name: dispatcher}``, optionally of one module."""
    return {
        name: built
        for name, built in kernels.sources(module).items()
        if name.startswith(f"{__package__}.")
    }


def _touch(cell):
    cell[0] = 1


@functools.cache
def cuda_available():
    """Whether the numba-cuda package can compile and launch a kernel (device or
    simulator); the older ``numba.cuda`` bundled with numba is not a target."""
    if importlib.util.find_spec("numba_cuda") is None:
        return False
    try:
        from numba import cuda  # pylint: disable=import-outside-toplevel

        cell = cuda.to_device(np.zeros(1, dtype=np.int32))
        cuda.jit(_touch)[1, 1](cell)
        return bool(cell.copy_to_host()[0] == 1)
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def backend():
    """The active backend from ``SENTINEL_BACKEND`` (``cpu``|``cuda``|``auto``)."""
    want = os.environ.get("SENTINEL_BACKEND", "auto")
    if want == "auto":
        return "cuda" if cuda_available() else "cpu"
    if want not in BACKENDS:
        raise ValueError(f"SENTINEL_BACKEND={want!r}: expected cpu, cuda or auto")
    if want == "cuda" and not cuda_available():
        raise RuntimeError("SENTINEL_BACKEND=cuda but numba-cuda has no device")
    return want
