"""The scan's file walk fails closed on everything it cannot search.

Review follow-ups: ``Path.rglob`` skipped a directory it could not list without saying so,
a compressed container other than gzip was read raw and counted as scanned, a link to
nothing was dropped, and gzip had no size cap. Each is now reported unreadable.
"""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import os
import zipfile

import pytest

from sharpearena import secret_scan
from sharpearena.secret_scan import scan_for_secrets

SALT = b"SALT-0123456789abcdef-NEEDLE"


def _scan(tmp_path):
    return scan_for_secrets([tmp_path], [SALT])


def _zip(payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("data.jsonl", payload)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("name", "pack"),
    [
        ("data.zip", _zip),
        ("data.jsonl.bz2", bz2.compress),
        ("data.jsonl.xz", lzma.compress),
    ],
)
def test_an_unsupported_container_is_unreadable_not_clean(tmp_path, name, pack) -> None:
    (tmp_path / name).write_bytes(pack(b"prefix " + SALT + b" suffix"))
    report = _scan(tmp_path)
    assert not report.passed
    assert report.scanned == ()
    assert "compressed container not searched" in report.unreadable[0][1]


def test_a_zstd_frame_is_unreadable_by_its_magic(tmp_path) -> None:
    (tmp_path / "data.zst").write_bytes(b"\x28\xb5\x2f\xfd" + b"\x00" * 16)
    assert "zstd" in _scan(tmp_path).unreadable[0][1]


def test_gzip_is_searched_and_a_truncated_one_is_unreadable(tmp_path) -> None:
    packed = gzip.compress(b"log " + SALT)
    (tmp_path / "a.gz").write_bytes(packed)
    report = _scan(tmp_path)
    assert report.leaks and not report.unreadable
    (tmp_path / "a.gz").write_bytes(packed[:-12])
    report = _scan(tmp_path)
    assert report.unreadable and report.unreadable[0][1].startswith("gzip")


def test_gzip_past_the_cap_is_unreadable(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(secret_scan, "MAX_GZIP_BYTES", 1024)
    (tmp_path / "big.gz").write_bytes(gzip.compress(b"x" * 4096))
    report = _scan(tmp_path)
    assert "larger than 1024" in report.unreadable[0][1]


def test_a_dangling_link_is_unreadable(tmp_path) -> None:
    (tmp_path / "ok.txt").write_text("fine")
    try:
        (tmp_path / "gone.txt").symlink_to(tmp_path / "never-existed.txt")
    except OSError:
        pytest.skip("symlinks are not available to this user")
    report = _scan(tmp_path)
    assert [r for _p, r in report.unreadable] == ["dangling link"]
    assert not report.passed


@pytest.mark.skipif(
    os.name != "posix" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX permissions, not as root",
)
def test_a_directory_that_cannot_be_listed_is_unreadable(tmp_path) -> None:
    (tmp_path / "ok.txt").write_text("fine")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "hidden.txt").write_bytes(SALT)
    locked.chmod(0)
    try:
        report = _scan(tmp_path)
    finally:
        locked.chmod(0o700)
    assert not report.passed
    assert any(reason.startswith("list:") for _p, reason in report.unreadable)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
def test_a_fifo_is_unreadable_and_does_not_block(tmp_path) -> None:
    os.mkfifo(tmp_path / "pipe")
    report = _scan(tmp_path)
    assert [r for _p, r in report.unreadable] == ["not a regular file"]


def test_a_canary_repr_shows_its_id_not_its_token() -> None:
    pytest.importorskip("sharpearena.sharpearena_py")
    from sharpearena.sealed_material import new_sealed_material

    material = new_sealed_material(bytes(range(1, 33)))
    text = repr(material)
    for canary in material.canaries().values():
        assert canary.token not in text
        assert canary.id in text
