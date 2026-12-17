"""Shared Pydantic models used as graph inputs."""

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Filename-safe: these values end up in cache folders and LangGraph thread ids.
# Dots are allowed only between segments (no "..").
SAFE_ID_PATTERN = r"^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*$"

# Joins project and req_id into one key. It is in neither pattern, so the key is
# unambiguous, and it is safe in file names on Windows and Linux.
KEY_SEPARATOR = "@"


class Requirement(BaseModel):
    """One requirement to review; unknown keys and blank values are rejected.

    A req_id is only unique within a project, so a requirement is identified by
    ``key`` (``<req_id>@<project>``), never by ``req_id`` alone.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    req_id: str = Field(min_length=1, max_length=64, pattern=SAFE_ID_PATTERN)
    project: str = Field(min_length=1, max_length=64, pattern=SAFE_ID_PATTERN)
    text: str = Field(min_length=1, max_length=5000)

    @field_validator("project", mode="before")
    @classmethod
    def _spaces_to_underscores(cls, value):
        # Project names are often written with spaces ("Login Project"); the key
        # becomes a folder name, so each run of whitespace becomes one underscore.
        if isinstance(value, str):
            return re.sub(r"\s+", "_", value.strip())
        return value

    @property
    def key(self) -> str:
        # A plain property, not a computed field: model_dump() must round-trip
        # back through this model, and extra="forbid" would reject a "key" entry.
        return f"{self.req_id}{KEY_SEPARATOR}{self.project}"
