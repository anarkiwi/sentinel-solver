"""The CSDb release boots on vagrant-moses to a game image whose own generator builds
the model's board, and the download cache refuses a file that is not the pinned
release."""

import hashlib
import io
import os

import pytest

from sentinel import emu, landscape
from sentinel.tests import csdb, oracle

needs_d64 = pytest.mark.skipif(
    not os.path.exists(csdb.D64), reason="CSDb release not cached"
)
URL = "https://csdb.invalid/x.d64"


def _quiet(_msg):
    pass


def test_fetch_checks_the_cached_file(tmp_path):
    path = tmp_path / "x.d64"
    path.write_bytes(b"release")
    assert (
        csdb.fetch(path=str(path), sha256=hashlib.sha256(b"release").hexdigest())
        == b"release"
    )
    with pytest.raises(RuntimeError):
        csdb.fetch(path=str(path), sha256=hashlib.sha256(b"other").hexdigest())


@needs_d64
def test_the_booted_release_generates_the_models_board(tmp_path, monkeypatch):
    image = bytes(emu.boot().ram)
    assert image[csdb.SIG_ADDR : csdb.SIG_ADDR + 3] == csdb.SIG_BYTES
    path = tmp_path / "stage2.bin"
    path.write_bytes(image)
    monkeypatch.setattr(oracle, "IMG", str(path))
    for number in (0, 0x0042, 0x0335):
        rom = bytes(oracle.generate(number)[0x0400:0x0800])
        assert rom == bytes(landscape.generate(number).mem[0x0400:0x0800]), number


def test_fetch_downloads_once_and_refuses_a_wrong_file(tmp_path, monkeypatch):
    served = []

    def urlopen(req, timeout):
        served.append(req.full_url)
        return io.BytesIO(b"release")

    monkeypatch.setattr(csdb.urllib.request, "urlopen", urlopen)
    path = str(tmp_path / "cache" / "x.d64")
    want = hashlib.sha256(b"release").hexdigest()
    for _ in range(2):
        assert csdb.fetch(URL, path, want, log=_quiet) == b"release"
    assert served == [URL]
    with pytest.raises(RuntimeError):
        csdb.fetch(
            URL,
            str(tmp_path / "y.d64"),
            hashlib.sha256(b"other").hexdigest(),
            log=_quiet,
        )
    assert not os.path.exists(tmp_path / "y.d64")


@needs_d64
def test_main_builds_the_image_once(tmp_path, capsys):
    path = tmp_path / "stage2.bin"
    assert csdb.main(["--out", str(path)]) == 0
    built = path.read_bytes()
    assert built[csdb.SIG_ADDR : csdb.SIG_ADDR + 3] == csdb.SIG_BYTES
    path.write_bytes(b"kept")
    assert csdb.main(["--out", str(path)]) == 0
    assert path.read_bytes() == b"kept" and "present" in capsys.readouterr().out
    assert csdb.main(["--out", str(path), "--force"]) == 0
    assert path.read_bytes() == built


def test_invalid_image_cannot_replace_the_cached_game(tmp_path):
    path = tmp_path / "stage2.bin"
    path.write_bytes(b"kept")
    with pytest.raises(ValueError):
        csdb.write(bytes(0x10000), str(path))
    assert path.read_bytes() == b"kept"


@needs_d64
def test_release_program_includes_load_address():
    assert hashlib.sha256(csdb.prg(csdb.fetch())).hexdigest() == (
        "9b381e8c15a9299b73fc7bc9ff23ed5eb049e236bb236e510b94ab427da63c8a"
    )


def test_program_requires_one_intact_prg():
    from vagrant_moses import media

    geometry = next(g for g in media.GEOMETRIES if g.name == "d64")
    disk = media.format(geometry, "TEST", "01")
    media.write_file(disk, "NOTES", b"text", ftype="SEQ")
    with pytest.raises(RuntimeError, match="0 PRG"):
        csdb.prg(disk)
    data = b"\x01\x08" + bytes(range(256))
    media.write_file(disk, "GAME", data)
    assert csdb.prg(disk) == data
    entry = media.read_directory(disk).entries[-1]
    broken = disk.copy()
    broken[geometry.offset(entry.track, entry.sector)] = 0xFF
    with pytest.raises(RuntimeError, match="GAME:"):
        csdb.prg(broken)
    media.write_file(disk, "SECOND", data)
    with pytest.raises(RuntimeError, match="2 PRG"):
        csdb.prg(disk)
