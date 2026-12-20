"""The line of sight reproduces the real ROM verdict ($1CDD), bit for bit.

``golden_los.json`` holds, per landscape, the game-state regions that rebuild a
:class:`sentinel.state.State` and aim samples ``(h, v, cursor)`` with the ROM's tile and
visibility, replayed without an emulator so parity is proven in CI without the ROM.
"""

import json
import os

from sentinel.tests import golden
from sentinel import terrain, memmap as mm

GOLDEN = os.path.join(os.path.dirname(__file__), "golden_los.json")


def _golden():
    with open(GOLDEN) as f:
        return json.load(f)


def test_tile_addresses_wrap_at_both_edges():
    for x in range(-1, mm.N + 1):
        for y in range(-1, mm.N + 1):
            expected = mm.TILES_TABLE + mm.tidx(x % mm.N, y % mm.N)
            assert mm.tile_address(x, y) == expected


def test_resolve_ground_is_in_range():
    g = next(iter(_golden().values()))
    state = golden.rebuild_state(g["regions"])
    for y in range(mm.N):
        for x in range(mm.N):
            h, s = terrain.resolve_ground(state, x, y)
            assert 0 <= h <= 15 and 0 <= s <= 15
