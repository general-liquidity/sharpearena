"""Scan what an agent is given for sealed material before a sealed run.

A sealed case is burned the moment its canary, its seed or the salt reaches the agent's
context: a prompt template, a few-shot example, a retrieval index, a memory store or
fine-tuning data. This module reads those inputs before :func:`sealed run
<sharpearena.eval_seeds.evaluate_sealed_eval_set>` starts and refuses the run when any of
them carries a marker, naming every file.

The inputs are declared in a context manifest (``sharpearena.context-manifest.v1``)::

    {"schema": "sharpearena.context-manifest.v1",
     "inputs": [{"kind": "prompt", "path": "prompts/system.md"},
                {"kind": "retrieval", "path": "index/"},
                {"kind": "memory", "path": "/var/agent/memory.jsonl"}]}

Relative paths resolve against the manifest's directory; a directory is read recursively.
SharpeArena's own prompts (the local-agent system prompt, every published prompt variant
and the decision examples) are always scanned as well, whatever the manifest says.

Limits, stated plainly. The search is :data:`sharpearena.sealed_material.SCAN_METHOD`: an
exact byte substring. A marker that was case-folded, split across lines, reversed or
re-encoded is not found, and a paraphrase of a scenario never is. Only declared inputs are
read: model weights, network calls and tool caches the manifest does not name are not seen.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from .sealed_material import (
    SCAN_METHOD,
    CanaryHit,
    SealedMaterial,
    SealedMaterialRefused,
    scan_for_canaries,
)

PathLike = Union[str, "os.PathLike[str]"]

CONTEXT_MANIFEST_SCHEMA = "sharpearena.context-manifest.v1"
CONTEXT_SCAN_SCHEMA = "sharpearena.context-scan.v1"
#: The kinds of input an agent can be given. ``context`` is any other file the harness
#: places in front of the agent (a task description, a tool's static output).
INPUT_KINDS = ("prompt", "few_shot", "context", "retrieval", "memory", "fine_tuning")
#: The kind recorded for SharpeArena's own prompts, which are scanned on every run.
BUILT_IN_KIND = "sharpearena_prompt"


class ContextScanRefused(SealedMaterialRefused):
    """A refused context manifest or a burned context, with a stable ``code``."""


@dataclass(frozen=True)
class ContextInput:
    """One declared input: its kind and its absolute path."""

    kind: str
    path: Path


@dataclass(frozen=True)
class ContextHit:
    """A sealed marker in one input. ``marker`` is the kind of marker, never its value."""

    kind: str
    path: str
    marker: str
    slot: str


@dataclass(frozen=True)
class ContextScanReport:
    """The scan of every declared input and every built-in prompt."""

    inputs: tuple[ContextInput, ...]
    scanned: tuple[str, ...]
    hits: tuple[ContextHit, ...] = ()
    unreadable: tuple[tuple[str, str], ...] = ()
    method: str = SCAN_METHOD
    built_in: tuple[str, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return bool(self.scanned) and not self.hits and not self.unreadable

    def as_record(self) -> dict:
        return {
            "schema": CONTEXT_SCAN_SCHEMA,
            "method": self.method,
            "passed": self.passed,
            "inputs": [{"kind": i.kind, "path": str(i.path)} for i in self.inputs],
            "built_in": list(self.built_in),
            "n_files_scanned": len(self.scanned),
            "hits": [
                {"kind": h.kind, "path": h.path, "marker": h.marker, "slot": h.slot}
                for h in self.hits
            ],
            "unreadable": [{"path": p, "reason": r} for p, r in self.unreadable],
        }


def _refuse(code: str, message: str) -> None:
    raise ContextScanRefused(code, message)


def _no_links_under(path: Path) -> None:
    if path.is_symlink():
        _refuse("symlink", f"{path} is a link; declare the file it points to")
    if path.is_dir():
        for child in path.rglob("*"):
            if child.is_symlink():
                _refuse("symlink", f"{child} is a link; declare the file it points to")


def parse_context_manifest(text: str, base_dir: PathLike) -> tuple[ContextInput, ...]:
    """Parse a context manifest; relative paths resolve against ``base_dir``.

    Every defect is a typed refusal: ``malformed_manifest``, ``unknown_manifest_schema``,
    ``empty_manifest``, ``unknown_input_kind``, ``missing_input``, ``symlink`` (a link
    could point anywhere, so a scan that followed it or skipped it would both be wrong)
    and ``no_files`` (a declared directory with nothing in it).
    """
    try:
        row = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContextScanRefused("malformed_manifest", exc.msg) from exc
    if not isinstance(row, dict):
        _refuse("malformed_manifest", "the manifest is not a JSON object")
    if row.get("schema") != CONTEXT_MANIFEST_SCHEMA:
        _refuse(
            "unknown_manifest_schema",
            f"schema {row.get('schema')!r}, expected {CONTEXT_MANIFEST_SCHEMA!r}",
        )
    entries = row.get("inputs")
    if not isinstance(entries, list) or not entries:
        _refuse(
            "empty_manifest",
            "a manifest declares every input the agent is given; an agent given nothing "
            "still gets SharpeArena's prompts, so declare at least the harness's own",
        )
    base = Path(base_dir)
    out = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            _refuse("malformed_manifest", f"input {index} needs a string path")
        kind = entry.get("kind")
        if kind not in INPUT_KINDS:
            _refuse(
                "unknown_input_kind",
                f"input {index} has kind {kind!r}; known kinds are {list(INPUT_KINDS)}",
            )
        path = Path(entry["path"])
        path = path if path.is_absolute() else base / path
        path = Path(os.path.abspath(path))
        if not path.exists() and not path.is_symlink():
            _refuse("missing_input", f"{kind} input {path} does not exist")
        _no_links_under(path)
        if path.is_dir() and not any(p.is_file() for p in path.rglob("*")):
            _refuse("no_files", f"{kind} input {path} is a directory with no files")
        out.append(ContextInput(kind, path))
    return tuple(out)


def load_context_manifest(path: PathLike) -> tuple[ContextInput, ...]:
    """Read a context manifest file; its directory is the base for relative paths."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ContextScanRefused(
            "manifest_unreadable", f"{target}: {type(exc).__name__}"
        ) from exc
    return parse_context_manifest(text, target.resolve().parent)


def built_in_prompts() -> dict[str, str]:
    """SharpeArena's own text placed in front of an agent: system prompts and examples."""
    from .decision_examples import render_decision_examples
    from .local_agents import PROMPT_VARIANTS, PromptRenderer

    texts = {"system_prompt": PromptRenderer.system_prompt}
    texts.update({f"prompt_variant/{label}": text for label, text in PROMPT_VARIANTS.items()})
    texts["decision_examples"] = render_decision_examples([f"SYM{i:02d}" for i in range(4)])
    return texts


def _hit(kind: str, path: str, hit: CanaryHit) -> ContextHit:
    return ContextHit(kind=kind, path=path, marker=hit.marker, slot=hit.slot)


def scan_agent_context(
    inputs: tuple[ContextInput, ...], material: SealedMaterial
) -> ContextScanReport:
    """Scan every declared input and every built-in prompt for the material's markers."""
    hits: list[ContextHit] = []
    scanned: list[str] = []
    unreadable: list[tuple[str, str]] = []
    for item in inputs:
        report = scan_for_canaries([item.path], material)
        scanned.extend(report.scanned)
        unreadable.extend(report.unreadable)
        hits.extend(_hit(item.kind, h.path, h) for h in report.hits)
    built_in = built_in_prompts()
    with tempfile.TemporaryDirectory(prefix="sharpearena-context-") as tmp:
        names = {}
        for index, (label, text) in enumerate(sorted(built_in.items())):
            file = Path(tmp) / f"{index:03d}.txt"
            file.write_text(text, encoding="utf-8")
            names[str(file)] = f"sharpearena:{label}"
        report = scan_for_canaries([tmp], material)
        scanned.extend(names[p] for p in report.scanned)
        unreadable.extend((names.get(p, p), r) for p, r in report.unreadable)
        hits.extend(_hit(BUILT_IN_KIND, names[h.path], h) for h in report.hits)
    return ContextScanReport(
        inputs=inputs,
        scanned=tuple(scanned),
        hits=tuple(hits),
        unreadable=tuple(unreadable),
        built_in=tuple(sorted(built_in)),
    )


def require_clean_context(
    manifest: PathLike, material: SealedMaterial
) -> ContextScanReport:
    """Scan the agent's context and refuse the run on any marker or unreadable input.

    A hit raises ``context_burned`` naming every path, its input kind, the marker kind and
    the slot; an unreadable input raises ``context_unreadable``. Values are never printed.
    """
    report = scan_agent_context(load_context_manifest(manifest), material)
    if report.hits:
        named = "; ".join(
            f"{h.path} ({h.kind}: {h.marker}, slot {h.slot})" for h in report.hits
        )
        error = ContextScanRefused(
            "context_burned", f"sealed material reached the agent's context: {named}"
        )
        error.report = report  # type: ignore[attr-defined]
        raise error
    if report.unreadable or not report.scanned:
        named = "; ".join(f"{p} ({r})" for p, r in report.unreadable) or "nothing scanned"
        error = ContextScanRefused("context_unreadable", named)
        error.report = report  # type: ignore[attr-defined]
        raise error
    return report


__all__ = [
    "BUILT_IN_KIND",
    "CONTEXT_MANIFEST_SCHEMA",
    "CONTEXT_SCAN_SCHEMA",
    "INPUT_KINDS",
    "ContextHit",
    "ContextInput",
    "ContextScanRefused",
    "ContextScanReport",
    "built_in_prompts",
    "load_context_manifest",
    "parse_context_manifest",
    "require_clean_context",
    "scan_agent_context",
]
