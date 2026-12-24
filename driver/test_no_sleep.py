"""Guard: the live-play path must be 100% event driven -- no host wall-clock waits.

A ``time.sleep`` there is warp-dependent by construction (the same delay spans several
times as many emulated frames with warp on), so measured frame counts silently change
with recording on/off. Waits belong on a PC or memory predicate (``driver.clock``).
"""

import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))

LIVE_MODULES = [
    "driver/kbd_aim.py",
    "driver/core.py",
    "driver/clock.py",
    "driver/play_player.py",
    "driver/boot.py",
    "driver/prog.py",
    "driver/kbd_prog.py",
    "driver/search_player.py",
]


def _root(attr):
    node = attr.value
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _sleep_names(tree):
    """(aliases of the ``time`` module, bare names bound to ``time.sleep``)."""
    mods, bare = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "time" or a.name.startswith("time."):
                    mods.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module == "time":
            for a in node.names:
                if a.name == "sleep":
                    bare.add(a.asname or a.name)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
            if node.value.attr == "sleep" and _root(node.value) in mods:
                bare.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return mods, bare


def _sleep_calls(tree):
    """Line spans of every call that resolves to ``time.sleep``."""
    mods, bare = _sleep_names(tree)
    spans = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (isinstance(f, ast.Name) and f.id in bare) or (
            isinstance(f, ast.Attribute) and f.attr == "sleep" and _root(f) in mods
        ):
            spans.append((node.lineno, node.end_lineno or node.lineno))
    return spans


def test_live_play_path_has_no_wall_clock_sleeps():
    root = os.path.dirname(HERE)
    calls = []
    for rel in LIVE_MODULES:
        with open(os.path.join(root, rel)) as fh:
            tree = ast.parse(fh.read())
        calls.extend(f"{rel}:{lo}" for lo, _ in _sleep_calls(tree))
    assert not calls, "Use a PC or memory predicate for " + ", ".join(calls)
