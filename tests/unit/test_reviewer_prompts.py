"""The reviewer prompt v1.2.0 renders cleanly and its set resolves."""

import pytest

from aiswre.core.config import PromptConfig
from aiswre.prompts._registry import list_sets, load_set
from aiswre.utils import render_prompt

SYSTEM = "reviewer/system/v1.2.0/template.jinja2"
USER = "reviewer/user/v1.2.0/template.jinja2"


@pytest.mark.parametrize("flag, text", [(True, "true"), (False, "false")])
def test_enable_split_is_rendered_into_the_user_message(flag, text):
    rendered = render_prompt(USER, requirements="REQ-1: The pump shall stop.", enable_split=flag)

    assert f"(true|false): {text}\n" in rendered
    assert "{enable_split}" not in rendered
    assert "REQ-1: The pump shall stop." in rendered


def test_system_prompt_has_no_stray_commas_or_placeholders():
    rendered = render_prompt(SYSTEM)

    assert ", ," not in rendered
    assert "test 2," not in rendered
    assert "{requirements}" not in rendered


def test_prompt_keys_agree_between_system_and_examples():
    system = render_prompt(SYSTEM)
    user = render_prompt(USER, requirements="x", enable_split=True)

    for key in ("passive_voice_detected", "vague_terms", "open_ended_phrases", "escape_clauses"):
        assert key in system and key in user
    for retired in ("active_voice", "vague terms", "open_ended_clauses"):
        assert retired not in system


def test_defaults_point_at_the_fixed_version():
    config = PromptConfig()

    assert config.reviewer_system == SYSTEM
    assert config.reviewer_user == USER


def test_the_new_set_pins_the_fixed_version_and_the_old_one_is_kept():
    assert {"reviewer_ver1", "reviewer_ver2"} <= set(list_sets())

    config = PromptConfig.from_set("reviewer_ver2")
    assert (config.reviewer_system, config.reviewer_user) == (SYSTEM, USER)
    assert PromptConfig.from_set("reviewer_ver1").reviewer_system == "reviewer/system/v1.1.0/template.jinja2"
    assert load_set("reviewer_ver1")["reviewer"]["system"].version == "v1.1.0"
