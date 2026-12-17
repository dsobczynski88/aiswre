"""Prompt rendering."""
import re
from functools import lru_cache
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from aiswre.prompts._registry import PROMPTS_DIR


@lru_cache(maxsize=1)
def _env() -> Environment:
    # StrictUndefined turns a misspelt template variable into an error when the
    # template is rendered, instead of an empty string silently sent to the model.
    return Environment(
        loader=FileSystemLoader(str(PROMPTS_DIR)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


def render_prompt(template_path: str, **variables: Any) -> str:
    """Render a template path relative to the prompts folder.

    ``reviewer/system/v1.1.0/template.jinja2`` is rendered once, when the node is
    built. ``reviewer/user/v1.1.0/template.jinja2`` is rendered per call, with the
    record's variables.
    """
    return _env().get_template(template_path).render(**variables)

def extract_prompt_version(template_path: str) -> str:
    """``'reviewer/system/v1.1.0/template.jinja2'`` -> ``'v1.1.0'``; a team prefix is kept."""
    match = re.search(r"((?:[a-z][a-z0-9]*-)?v\d+\.\d+\.\d+)", template_path)
    return match.group(1) if match else "default"
