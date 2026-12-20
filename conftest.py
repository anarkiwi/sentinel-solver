import os
import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(ROOT, "out", "sentinel_stage2.bin")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "oracle: test drives the real 6502 code (needs out/sentinel_stage2.bin)",
    )
    config.addinivalue_line(
        "markers", "gpu: needs numba-cuda (real device or the simulator)"
    )
    _cap_numba_threads()
    _build_image()


def _build_image():
    """Build the oracle image from the CSDb release when absent, once, in the
    controller (xdist workers start after it); offline it stays absent and skips."""
    if os.path.exists(IMG) or os.environ.get("PYTEST_XDIST_WORKER"):
        return
    from vagrant_moses.roms import RomFetchError

    try:
        from sentinel.tests import csdb

        csdb.build(IMG)
    except (OSError, RomFetchError) as exc:
        print(f"oracle image unavailable ({exc}); oracle tests skip")


def _cap_numba_threads():
    """Prevent nested Numba parallelism under xdist unless explicitly enabled."""
    if os.environ.get("NUMBA_NUM_THREADS") or not os.environ.get("PYTEST_XDIST_WORKER"):
        return
    try:
        import numba
    except ImportError:
        return
    numba.set_num_threads(1)


def pytest_collection_modifyitems(config, items):
    # Only `oracle` tests (differential against the real 6502) need the ROM fixture.
    if os.path.exists(IMG):
        return
    if os.environ.get("SENTINEL_REQUIRE_ORACLE"):
        raise pytest.UsageError(f"SENTINEL_REQUIRE_ORACLE set but {IMG} is absent")
    no_img = pytest.mark.skip(reason="needs out/sentinel_stage2.bin fixture")
    for item in items:
        if item.get_closest_marker("oracle"):
            item.add_marker(no_img)


@pytest.fixture
def new_state():
    """Fresh mutable state for the landscape number a player types."""
    from sentinel import landscape
    from sentinel.tests import golden

    return lambda number=0: golden.board(landscape.seed_for(number))


@pytest.fixture
def new_game(new_state):
    """Fresh game at the ROM's entry point."""
    from sentinel.game import Game

    return lambda number=0: Game.at_entry(new_state(number))
