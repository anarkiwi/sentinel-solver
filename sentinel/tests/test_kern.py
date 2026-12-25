"""The spec layer: the subset every ``@spec`` kernel stays inside, backend selection, and
CPU-versus-CUDA bit identity (real GPU when present, numba's simulator in CI)."""

import ast
import importlib
import inspect
import os
import subprocess
import sys
import textwrap

import pytest

from sentinel import kern

FLOAT_OK = {"_cell_span", "_cell_last"}
CASTS = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
BUILTINS = {"min", "max", "int", "range", "abs"}
BANNED = (
    ast.Raise,
    ast.Try,
    ast.With,
    ast.Assert,
    ast.Global,
    ast.Nonlocal,
    ast.Lambda,
    ast.List,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
    ast.Pow,
)
for _mod in (
    "landtable",
    "sight_jit",
    "exposure_jit",
    "objectcost",
    "pricing_jit",
    "projector_jit",
    "rendercost",
):
    importlib.import_module(f"sentinel.{_mod}")
SPECS = sorted(kern.specs().items())


@pytest.fixture(autouse=True)
def cpu_backend(monkeypatch):
    """Tests pick a backend explicitly; the reference side is always the CPU path."""
    monkeypatch.setenv("SENTINEL_BACKEND", "cpu")


def callees(disp):
    """The names a spec's globals bind to specs, its own among them."""
    registered = set(kern.specs().values())
    return {
        name
        for name, value in disp.py_func.__globals__.items()
        if callable(value) and value.__hash__ and value in registered
    }


def violations(source, name, peers=()):
    """The ways a spec's ``source`` leaves the subset."""
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    floats = name in FLOAT_OK
    out = []
    for node in ast.walk(tree):
        if isinstance(node, BANNED):
            out.append(type(node).__name__)
        elif isinstance(node, ast.Div) and not floats:
            out.append("float division")
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            if not floats:
                out.append("float constant")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id == name:
                    out.append("recursion")
                elif func.id not in BUILTINS and func.id not in peers:
                    out.append(f"call {func.id}")
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                cast = func.value.id == "np" and func.attr in CASTS
                if not cast and not (floats and func.value.id == "math"):
                    out.append(f"call {func.value.id}.{func.attr}")
            else:
                out.append("indirect call")
    return out


def test_specs_registered():
    names = set(kern.specs())
    assert {
        "sentinel.los_jit.march",
        "sentinel.los_jit._edge",
        "sentinel.rendercost._edge",
        "sentinel.sight_jit._can_see_object",
    } <= names
    assert kern.specs("sentinel.landtable").keys() == {
        "sentinel.landtable._cell_last",
        "sentinel.landtable._stop_one",
    }


def test_cache_follows_an_inlined_constant():
    """A cost constant of another module renames the cache entries of the kernels that
    inline it, and only those."""
    script = """
from sentinel import passcost
passcost.MUL8_BIT += {}
from sentinel import landtable, los_jit, pricing_jit
for fn in (pricing_jit.render_many, los_jit._march_batch_parallel, landtable.stop_cells):
    print(fn.py_func.__qualname__)
"""
    (price, march, stop), (price_edit, march_edit, stop_edit) = (
        subprocess.run(
            [sys.executable, "-c", script.format(bump)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        for bump in (0, 1)
    )
    assert price != price_edit and march != march_edit
    assert stop == stop_edit


@pytest.mark.parametrize("name,disp", SPECS, ids=[n for n, _ in SPECS])
def test_spec_subset(name, disp):
    assert not disp.targetoptions.get("fastmath")
    source = inspect.getsource(disp.py_func)
    assert not violations(source, name.rpartition(".")[2], callees(disp))


@pytest.mark.parametrize(
    "source,expect",
    [
        ("def f(a):\n    return np.zeros(a)\n", "call np.zeros"),
        ("def f(a):\n    raise ValueError(a)\n", "Raise"),
        ("def f(a):\n    return a / 2\n", "float division"),
        ("def f(a):\n    return f(a - 1)\n", "recursion"),
        ("def f(a):\n    return [a]\n", "List"),
        ("def f(a):\n    return a * 0.5\n", "float constant"),
        ("def f(a):\n    return g(a)\n", "call g"),
    ],
)
def test_lint_rejects(source, expect):
    assert expect in violations(source, "f")


def test_backend_env(monkeypatch):
    monkeypatch.setenv("SENTINEL_BACKEND", "cpu")
    assert kern.backend() == "cpu"
    monkeypatch.setenv("SENTINEL_BACKEND", "bogus")
    with pytest.raises(ValueError):
        kern.backend()
    monkeypatch.setenv("SENTINEL_BACKEND", "auto")
    assert kern.backend() == ("cuda" if kern.cuda_available() else "cpu")
    if not kern.cuda_available():
        monkeypatch.setenv("SENTINEL_BACKEND", "cuda")
        with pytest.raises(RuntimeError):
            kern.backend()


_NEEDS = pytest.mark.skipif(not kern.cuda_available(), reason="needs numba-cuda")


def gpu(fn):
    """Mark a test as needing numba-cuda: skipped without a device or the simulator."""
    return pytest.mark.gpu(_NEEDS(fn))


SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
BOARDS = (335, 42) if SIM else (0, 42, 335, 1442)
