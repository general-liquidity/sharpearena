"""Scan produced files for a secret in every encoding a careless writer could use.

A sealed evaluation is only as hidden as its salt and the seeds derived from it. The
commit-reveal workflow (:mod:`sharpearena.eval_seeds`) keeps the salt out of what it
writes by construction; this module checks that promise on the files themselves, after the
fact, so a later change that logs, serializes or embeds the secret is caught.

:func:`secret_forms` expands one secret into the byte strings that would betray it: the raw
bytes, lower and upper hex, percent-encoding, a JSON byte array, and standard and URL-safe
base64 at each of the three alignments a secret can start at inside a longer encoded blob.
:func:`scan_for_secrets` reads every file under the given paths, decompresses gzip files,
and looks for every form of every secret, plus any extra literal needles such as derived
seeds that must stay hidden until the reveal.

The scan fails closed. A file it cannot read, a gzip file it cannot decompress (or one that
expands past :data:`MAX_GZIP_BYTES`), a directory it cannot list, a link that points
nowhere, anything that is not a regular file (a FIFO would block the scan), a compressed
container it cannot open (zip, bzip2, xz, zstd), and a scan that found no file at all are
each failures, never a clean result.
"""

from __future__ import annotations

import base64
import json
import os
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence, Union

Secret = Union[bytes, bytearray, memoryview, str]
PathLike = Union[str, "os.PathLike[str]"]

# Shortest secret accepted. A shorter one has encoded forms short enough to match unrelated
# bytes by chance, so it is refused rather than scanned with a result nobody can trust.
MIN_SECRET_BYTES = 8
#: Largest decompressed size read from one gzip file; a larger one is reported unreadable.
MAX_GZIP_BYTES = 1 << 30
#: Compressed containers the scan cannot open. Read raw, a needle inside them would be
#: missed while the file counted as scanned, so each is reported unreadable instead.
UNSUPPORTED_CONTAINERS = {
    b"PK\x03\x04": "zip",
    b"BZh": "bzip2",
    b"\xfd7zXZ\x00": "xz",
    b"\x28\xb5\x2f\xfd": "zstd",
}


def _as_bytes(secret: Secret) -> bytes:
    raw = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
    if len(raw) < MIN_SECRET_BYTES:
        raise ValueError(
            f"a scanned secret must be at least {MIN_SECRET_BYTES} bytes (got {len(raw)})"
        )
    return raw


def _base64_fragments(raw: bytes, encode) -> list[bytes]:
    """Encoded fragments that appear wherever ``raw`` sits in a longer base64 stream.

    Base64 maps 3-byte groups to 4 characters, so the encoding of ``raw`` inside a larger
    buffer depends on its offset modulo 3. For each offset, pad ``raw`` on the left to that
    alignment, encode, and keep only the characters that depend on ``raw`` alone.
    """
    fragments = []
    for offset in range(3):
        encoded = encode(b"\x00" * offset + raw)
        # Characters touching the padding bytes or the unfinished last group vary with the
        # neighbours, so drop them on both ends.
        head = ((offset + 2) // 3) * 4 if offset else 0
        tail = (offset + len(raw)) % 3
        end = len(encoded) - (4 if tail else 0)
        fragment = encoded[head:end].rstrip(b"=")
        if len(fragment) >= 4:
            fragments.append(fragment)
    return fragments


def secret_forms(secret: Secret) -> dict[str, bytes | list[bytes]]:
    """Every byte string that would reveal ``secret`` in a file, by encoding name."""
    raw = _as_bytes(secret)
    return {
        "raw": raw,
        "hex": raw.hex().encode("ascii"),
        "hex_upper": raw.hex().upper().encode("ascii"),
        "percent": "".join(f"%{b:02X}" for b in raw).encode("ascii"),
        "percent_lower": "".join(f"%{b:02x}" for b in raw).encode("ascii"),
        "json_byte_array": json.dumps(list(raw)).encode("ascii")[1:-1],
        "json_byte_array_compact": json.dumps(list(raw), separators=(",", ":")).encode(
            "ascii"
        )[1:-1],
        "base64": _base64_fragments(raw, base64.b64encode),
        "base64_urlsafe": _base64_fragments(raw, base64.urlsafe_b64encode),
    }


@dataclass(frozen=True)
class SecretScanReport:
    """What :func:`scan_for_secrets` found. ``passed`` is the only verdict to read."""

    scanned: tuple[str, ...]
    leaks: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    unreadable: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return bool(self.scanned) and not self.leaks and not self.unreadable


def _files(paths: Iterable[PathLike]) -> tuple[list[Path], list[tuple[str, str]]]:
    """Every file under ``paths``, and every place the walk could not see into.

    ``os.walk`` with an ``onerror`` hook, because ``Path.rglob`` skips a directory it
    cannot list without saying so, and a skipped directory would read as clean.
    """
    out: list[Path] = []
    unlistable: list[tuple[str, str]] = []
    for p in paths:
        path = Path(p)
        if path.is_dir() and not path.is_symlink():
            def record(error: OSError) -> None:
                unlistable.append((str(error.filename), f"list: {type(error).__name__}"))

            for root, _dirs, names in sorted(os.walk(path, onerror=record)):
                out.extend(Path(root) / name for name in sorted(names))
        else:
            out.append(path)
    return out, unlistable


def _read(path: Path) -> tuple[bytes | None, str]:
    """The bytes to search, or ``None`` and the reason the file cannot be searched."""
    try:
        if not path.is_file():
            kind = "dangling link" if path.is_symlink() else "not a regular file"
            return None, kind if path.exists() or path.is_symlink() else "FileNotFoundError"
        data = path.read_bytes()
    except OSError as exc:
        return None, type(exc).__name__
    for magic, name in UNSUPPORTED_CONTAINERS.items():
        if data.startswith(magic):
            return None, f"{name}: compressed container not searched"
    if path.suffix == ".gz" or data[:2] == b"\x1f\x8b":
        try:
            inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
            body = inflater.decompress(data, MAX_GZIP_BYTES + 1)
            if len(body) > MAX_GZIP_BYTES:
                return None, f"gzip: larger than {MAX_GZIP_BYTES} bytes"
            if not inflater.eof:
                return None, "gzip: EOFError"
        except zlib.error as exc:
            return None, f"gzip: {type(exc).__name__}"
        return body, ""
    return data, ""


def scan_for_secrets(
    paths: Iterable[PathLike],
    secrets: Sequence[Secret],
    extra_needles: Sequence[Union[str, bytes]] = (),
) -> SecretScanReport:
    """Scan every file under ``paths`` for every form of every secret.

    ``secrets`` are expanded through :func:`secret_forms`. ``extra_needles`` are matched
    literally, for values such as derived seeds that are not secret bytes themselves but
    must not appear before the reveal. Gzip files (``.gz`` or the gzip magic bytes) are
    scanned after decompression. A path that does not exist or cannot be read is reported as
    unreadable, which fails the scan.
    """
    if not secrets and not extra_needles:
        raise ValueError("nothing to scan for")
    needles: list[tuple[str, bytes]] = []
    for index, secret in enumerate(secrets):
        for name, form in secret_forms(secret).items():
            for value in form if isinstance(form, list) else [form]:
                needles.append((f"secret[{index}].{name}", value))
    for index, needle in enumerate(extra_needles):
        value = needle.encode("utf-8") if isinstance(needle, str) else bytes(needle)
        if not value:
            raise ValueError("an extra needle must be non-empty")
        needles.append((f"needle[{index}]", value))

    scanned: list[str] = []
    leaks: list[tuple[str, str]] = []
    files, unreadable = _files(paths)
    for path in files:
        data, reason = _read(path)
        if data is None:
            unreadable.append((str(path), reason))
            continue
        scanned.append(str(path))
        for name, value in needles:
            if value in data:
                leaks.append((str(path), name))
    return SecretScanReport(
        scanned=tuple(scanned), leaks=tuple(leaks), unreadable=tuple(unreadable)
    )


__all__ = [
    "MAX_GZIP_BYTES",
    "MIN_SECRET_BYTES",
    "UNSUPPORTED_CONTAINERS",
    "SecretScanReport",
    "scan_for_secrets",
    "secret_forms",
]
