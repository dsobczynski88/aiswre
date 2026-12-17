"""Prompt registry.

A prompt is either one template or a system/user pair.

Single template (one version folder)::

    prompts/<prompt>/<version>/template.jinja2
    prompts/<prompt>/<version>/meta.yaml

System and user pinned separately, so a set can reuse a system message
with a different user message::

    prompts/<prompt>/system/<version>/template.jinja2
    prompts/<prompt>/system/<version>/meta.yaml
    prompts/<prompt>/user/<version>/template.jinja2
    prompts/<prompt>/user/<version>/meta.yaml

Sets live in ``prompts/sets/<name>.yaml``. A version folder is the unit a set
pins. A wording change is a new folder next to the old one.

A published folder is immutable. ``meta.yaml`` records ``content_sha256`` of
``template.jinja2``, with line endings normalised so Windows and Linux agree.
``load_prompt`` recomputes that hash and refuses a template whose text no
longer matches, because the cache key is the version folder.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

PROMPTS_DIR = Path(__file__).parent
SETS_DIR = PROMPTS_DIR / "sets"
_MESSAGE_PARTS = ("system", "user")


@dataclass(frozen=True)
class ResolvedPrompt:
    prompt: str
    version: str
    template_path: Path
    meta: dict
    part: Optional[str] = None


def template_sha256(path: Path) -> str:
    """Hash of a template's text, with line endings normalised.

    Normalising means a Windows checkout (CRLF) and a Linux one (LF) agree.
    """
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_prompt(prompt: str, version: str, part: Optional[str] = None) -> ResolvedPrompt:
    """Load one version folder.

    ``part`` is ``"system"`` or ``"user"`` for a split prompt, and omitted for a
    single ``<prompt>/<version>/template.jinja2``. The folder is refused when
    ``meta.yaml`` has no ``content_sha256``, or when that hash is not the hash
    of ``template.jinja2``.
    """
    if part is not None and part not in _MESSAGE_PARTS:
        raise ValueError(f"prompt={prompt}: message part must be one of {_MESSAGE_PARTS}, got {part!r}")
    version_dir = PROMPTS_DIR / prompt / part / version if part else PROMPTS_DIR / prompt / version
    label = f"{prompt}/{part}/{version}" if part else f"{prompt}/{version}"
    template = version_dir / "template.jinja2"
    meta_path = version_dir / "meta.yaml"
    if not template.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"{label}: missing template.jinja2 or meta.yaml")
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    actual = template_sha256(template)
    if meta.get("content_sha256") != actual:
        raise ValueError(
            f"{label}: template text does not match meta.yaml content_sha256. "
            "Published versions are immutable; create a new version folder instead "
            f"(actual hash {actual})."
        )
    return ResolvedPrompt(
        prompt=prompt, version=version, template_path=template, meta=meta, part=part,
    )


def _resolve_prompt(prompt: str, pinned) -> dict[str, ResolvedPrompt]:
    """A version string is one template. A mapping pins system and user."""
    if isinstance(pinned, str):
        return {"template": load_prompt(prompt, pinned)}
    if not isinstance(pinned, dict):
        raise ValueError(
            f"prompt {prompt!r} must be a version string or a system/user mapping"
        )
    if set(pinned) != set(_MESSAGE_PARTS):
        raise ValueError(
            f"prompt {prompt!r} must pin both 'system' and 'user' "
            f"(got {sorted(pinned)})"
        )
    resolved = {}
    for part, version in pinned.items():
        if not isinstance(version, str):
            raise ValueError(
                f"prompt {prompt!r} part {part!r} must be a version string"
            )
        resolved[part] = load_prompt(prompt, version, part=part)
    return resolved


def load_set(set_name: str) -> dict[str, dict[str, ResolvedPrompt]]:
    """Resolve a set manifest to ``prompt name -> part -> ResolvedPrompt``.

    A single-template prompt uses the part name ``"template"``.
    """
    manifest_path = SETS_DIR / f"{set_name}.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"prompt set {set_name!r} not found at {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    return {
        prompt: _resolve_prompt(prompt, pinned) for prompt, pinned in manifest["prompts"].items()
    }


def list_sets(status: Optional[str] = None) -> list[str]:
    out = []
    for path in SETS_DIR.glob("*.yaml"):
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        if status is None or manifest.get("status") == status:
            out.append(manifest["set_name"])
    return sorted(out)
