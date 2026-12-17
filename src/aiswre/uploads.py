"""Reading an uploaded requirements file.

A .json file holds one array of requirement objects; a .jsonl file holds one object
per line. Every valid entry is kept, and each skipped one is reported as a warning.
Only a file with nothing usable, or a .json file that cannot be read at all, is
rejected.
"""

import json
import os
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from aiswre.agents.shared.core import Requirement

MAX_REPORTED_ERRORS = 20
MAX_REQUIREMENTS = int(os.getenv("MAX_REQUIREMENTS", "200"))


class RequirementsFileError(ValueError):
    """The upload cannot be used. ``total`` defaults to the number of messages."""

    def __init__(self, errors: list[str], total: int | None = None):
        self.errors = errors
        self.total = len(errors) if total is None else total
        super().__init__(f"{self.total} invalid item(s)")


@dataclass
class ParsedUpload:
    """Accepted requirements plus a warning for every entry that was skipped."""

    requirements: list[Requirement]
    skipped_count: int
    # Capped at MAX_REPORTED_ERRORS; skipped_count has the true total.
    warnings: list[str]


def _load_items(content: str, jsonl: bool) -> tuple[list[tuple[str, Any]], list[str]]:
    """Decode the file into (label, raw item) pairs plus warnings for unreadable lines.

    A .json file must be one array; a syntax error there is fatal because no
    item can be trusted. In a .jsonl file each line stands alone, so an
    unreadable line is skipped with a warning and the others are kept.
    """
    if not jsonl:
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise RequirementsFileError([f"line {e.lineno}, column {e.colno}: {e.msg}"])
        if not isinstance(data, list):
            raise RequirementsFileError(["top level must be a JSON array of requirement objects"])
        return [(f"item {n}", item) for n, item in enumerate(data, start=1)], []

    items: list[tuple[str, Any]] = []
    warnings: list[str] = []
    for line_no, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append((f"line {line_no}", json.loads(line)))
        except json.JSONDecodeError as e:
            warnings.append(f"line {line_no}: not uploaded, invalid JSON ({e.msg})")
    return items, warnings


def parse_requirements(content: str, *, jsonl: bool = False) -> ParsedUpload:
    """Keep every valid requirement and warn about each entry that was skipped.

    Only a file with nothing usable, or one that cannot be read at all, is rejected.
    """
    items, warnings = _load_items(content, jsonl)
    if len(items) > MAX_REQUIREMENTS:
        raise RequirementsFileError(
            [f"file has {len(items)} requirements; the limit is {MAX_REQUIREMENTS}"]
        )

    # Results are keyed by req_id + project, so that pair must be unique within a
    # job. A dict keeps first-seen order.
    seen: dict[str, Requirement] = {}

    for label, item in items:
        try:
            req = Requirement.model_validate(item)
        except ValidationError as e:
            # Report field and message only; the rejected value is not echoed back.
            problem = "; ".join(
                f"{'.'.join(map(str, err['loc'])) or 'item'}: {err['msg']}"
                for err in e.errors()
            )
            warnings.append(f"{label}: not uploaded, {problem}")
            continue

        # Both key parts passed the filename-safe pattern, so echoing the key is safe.
        first = seen.setdefault(req.key, req)
        if first is req:
            continue
        if req == first:
            warnings.append(
                f"{label}: not uploaded, exact duplicate of an earlier entry ({req.key!r})"
            )
        else:
            warnings.append(
                f"{label}: not uploaded, {req.key!r} was already used by an "
                "earlier entry with different text"
            )

    shown = warnings[:MAX_REPORTED_ERRORS]
    if not seen:
        raise RequirementsFileError(shown or ["file contains no requirements"], len(warnings) or 1)
    return ParsedUpload(
        requirements=list(seen.values()), skipped_count=len(warnings), warnings=shown
    )
