"""Published prompt text is locked to content_sha256 in meta.yaml."""

import pytest

from aiswre.prompts import _registry
from aiswre.prompts._registry import load_prompt, load_set, template_sha256


def test_published_sets_match_their_recorded_hashes():
    for name in ("reviewer_ver1", "reviewer_ver2"):
        for prompt in load_set(name)["reviewer"].values():
            assert prompt.meta["content_sha256"] == template_sha256(prompt.template_path)


def test_a_tampered_hash_is_refused(tmp_path, monkeypatch):
    version_dir = tmp_path / "reviewer" / "system" / "v9.9.9"
    version_dir.mkdir(parents=True)
    template = version_dir / "template.jinja2"
    template.write_text("hello\n", encoding="utf-8")
    (version_dir / "meta.yaml").write_text("content_sha256: 0000\n", encoding="utf-8")
    monkeypatch.setattr(_registry, "PROMPTS_DIR", tmp_path)

    with pytest.raises(ValueError, match=r"reviewer/system/v9.9.9") as raised:
        load_prompt("reviewer", "v9.9.9", part="system")

    assert template_sha256(template) in str(raised.value)
    assert "create a new version folder" in str(raised.value)


def test_a_missing_hash_is_refused(tmp_path, monkeypatch):
    version_dir = tmp_path / "reviewer" / "user" / "v9.9.9"
    version_dir.mkdir(parents=True)
    (version_dir / "template.jinja2").write_text("hello\n", encoding="utf-8")
    (version_dir / "meta.yaml").write_text("prompt: reviewer\n", encoding="utf-8")
    monkeypatch.setattr(_registry, "PROMPTS_DIR", tmp_path)

    with pytest.raises(ValueError, match="content_sha256"):
        load_prompt("reviewer", "v9.9.9", part="user")
