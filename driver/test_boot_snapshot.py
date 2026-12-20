"""Boot snapshot caching across VICE sessions."""

from unittest.mock import Mock
import pytest
from vice_driver import BinMon

from driver import boot


def test_saves_when_missing(tmp_path):
    bm = Mock(spec=BinMon)
    host = boot.save_boot_snapshot_if_missing(bm, str(tmp_path))
    assert host == str(tmp_path / boot.BOOT_VSF_NAME)
    bm.save_snapshot.assert_called_once_with("/renders/boot.vsf")


def test_skips_when_present(tmp_path):
    (tmp_path / boot.BOOT_VSF_NAME).write_bytes(b"snapshot")
    bm = Mock(spec=BinMon)
    assert boot.save_boot_snapshot_if_missing(bm, str(tmp_path)) is None
    bm.save_snapshot.assert_not_called()


def test_save_failure_is_nonfatal(tmp_path):
    bm = Mock(spec=BinMon)
    bm.save_snapshot.side_effect = RuntimeError("socket dropped")
    messages = []
    assert (
        boot.save_boot_snapshot_if_missing(bm, str(tmp_path), messages.append) is None
    )
    assert "socket dropped" in messages[-1]


@pytest.mark.parametrize("bridge", ["172.17.0.3", None])
def test_connect_uses_the_port_for_its_network(tmp_path, monkeypatch, bridge):
    monkeypatch.delenv("BINMON_HOST", raising=False)
    monkeypatch.delenv("BINMON_PORT", raising=False)
    monkeypatch.setattr(boot.ViceContainer, "kill_stale", Mock())
    container = boot.tape_container("game.tap", str(tmp_path / "renders"), print)
    container.bridge_ip = Mock(return_value=bridge)
    container.binmon_address = Mock(return_value=("127.0.0.1", 44551))
    constructor = Mock()
    monkeypatch.setattr(boot, "BinMon", constructor)
    bm = boot.connect(container, print)
    if bridge:
        constructor.assert_called_once_with(bridge, 6502)
        container.binmon_address.assert_not_called()
    else:
        constructor.assert_called_once_with("127.0.0.1", 44551)
    assert bm is constructor.return_value
    constructor.return_value.exit.assert_called_once_with()


def test_unusable_connection_is_closed(monkeypatch):
    monkeypatch.setenv("BINMON_HOST", "vice")
    monkeypatch.setenv("BINMON_PORT", "12345")
    bm = Mock(spec=BinMon)
    bm.exit.side_effect = OSError("disconnect")
    constructor = Mock(return_value=bm)
    monkeypatch.setattr(boot, "BinMon", constructor)
    with pytest.raises(OSError, match="disconnect"):
        boot.connect(Mock(), print)
    constructor.assert_called_once_with("vice", 12345)
    bm.close.assert_called_once_with()
