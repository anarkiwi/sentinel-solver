"""Build the oracle's game image from The Sentinel's CSDb release (id 233853).

The D64 is fetched once into ``out/csdb/`` (SHA-256 pinned) and its PRG RUN on
vagrant-moses (:func:`sentinel.emu.boot`) to the title's keyboard wait; that machine's
RAM becomes ``out/sentinel_stage2.bin``. Run as ``python -m sentinel.tests.csdb``.
"""

import hashlib
import os
import urllib.request

from vagrant_moses.media import TYPE_PRG, read_disk

from sentinel.tests import oracle

RELEASE = "https://csdb.dk/release/?id=233853"
D64_URL = "https://csdb.dk/getinternalfile.php/247149/Sentinel.d64"
D64_SHA256 = "352690551128b45799399b81bbe4038dfeae39bb12b32471790adea968d73314"
CACHE = os.path.join(os.path.dirname(oracle.IMG), "csdb")
D64 = os.path.join(CACHE, "Sentinel.d64")

SIG_ADDR = 0x35A4  # play_landscape: LDA player_object / STA, once the game is resident
SIG_BYTES = bytes((0xA5, 0x0B, 0x85))


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url=D64_URL, path=D64, sha256=D64_SHA256, log=print):
    """The release's D64 bytes, downloaded once into the cache and checked."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log(f"downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "sentinel-solver"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if _sha256(data) != sha256:
            raise RuntimeError(f"{url}: sha256 {_sha256(data)}, want {sha256}")
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        data = f.read()
    if _sha256(data) != sha256:
        raise RuntimeError(f"{path}: sha256 mismatch; delete it to re-download")
    return data


def prg(data):
    """Extract the single complete program including its load address."""
    programs = [item for item in read_disk(data) if item.ftype == TYPE_PRG]
    if len(programs) != 1:
        raise RuntimeError(f"{len(programs)} PRG files, want 1")
    program = programs[0]
    if program.error:
        raise RuntimeError(f"{program.name}: {program.error}")
    return program.data


def build(path=oracle.IMG, log=print):
    """Fetch, boot and write the oracle image to ``path``; returns ``path``."""
    from sentinel import emu

    return write(bytes(emu.boot().ram), path, log)


def write(image, path=oracle.IMG, log=print):
    """Write the title machine's RAM ``image`` to ``path`` atomically; returns ``path``."""
    if (
        len(image) != 0x10000
        or image[SIG_ADDR : SIG_ADDR + len(SIG_BYTES)] != SIG_BYTES
    ):
        raise ValueError("invalid title image")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(image)
    os.replace(path + ".part", path)
    log(f"wrote {path} (from {RELEASE})")
    return path


def main(argv=None):
    return oracle.image_main(argv, __doc__.splitlines()[0], build, "rebuild")


if __name__ == "__main__":
    raise SystemExit(main())
