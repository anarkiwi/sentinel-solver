"""Pause recording while the VIC shows a viewport of one colour."""

from unittest.mock import Mock, call
from vice_driver import BinMon
from vice_driver.binmon import CHECK_STORE

from driver import crt


def test_background_changes_pause_and_resume_recording():
    bm = Mock(spec=BinMon)
    bm.mem_get.side_effect = [bytes([0xF6, 0x06, 0x06]), bytes([0x00, 0x06, 0x02])]
    callback = crt.WATCH[CHECK_STORE, 0xD021]
    callback(bm)
    callback(bm)
    read = call.mem_get(0xD021, 0xD023, bank="io")
    assert bm.method_calls == [read, call.video_pause(), read, call.video_resume()]
