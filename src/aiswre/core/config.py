from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from aiswre.core.paths import PROJECT_ROOT


class PromptConfig(BaseModel):
    """Template paths used by each LLM node.

    A single-template prompt is ``<prompt>/<version>/template.jinja2``. A prompt
    with a system message and a user message is two paths, ``<prompt>_system``
    and ``<prompt>_user``, so a set can reuse one and swap the other.

    Use PromptConfig.from_set("set_name") to load from a named prompt set manifest.
    """

    # Folded into the cache key so two sets pinning the same node version never
    # read each other's results.
    set_name: Optional[str] = None
    reviewer_system: str = "reviewer/system/v1.2.0/template.jinja2"
    reviewer_user: str = "reviewer/user/v1.2.0/template.jinja2"

    @classmethod
    def from_set(cls, set_name: str) -> "PromptConfig":
        """Load prompt config from a named set manifest (e.g. "reviewer_ver1").

        Prompts the manifest does not pin keep the class defaults. A mapping pin
        (``system`` / ``user``) fills ``<prompt>_system`` and ``<prompt>_user``.
        """
        from aiswre.prompts._registry import PROMPTS_DIR, load_set

        resolved = load_set(set_name)
        kwargs = cls().model_dump()
        for prompt, parts in resolved.items():
            for part, resolved_prompt in parts.items():
                field = prompt if part == "template" else f"{prompt}_{part}"
                if field not in cls.model_fields:
                    raise ValueError(f"prompt set {set_name!r} names unknown prompt {field!r}")
                kwargs[field] = resolved_prompt.template_path.relative_to(PROMPTS_DIR).as_posix()
        kwargs["set_name"] = set_name
        return cls(**kwargs)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        populate_by_name=True,
        env_ignore_empty=True,
        extra="ignore",
    )
    openai_api_key: SecretStr
    openai_model: str 
    openai_base_url: Optional[str] = None
    max_requests_per_minute: int = 500
    max_tokens_per_minute: int = 100_000
    max_output_tokens: int = 4096
    max_tokens_param: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"
    llm_temperature: Optional[float] = None
    prompt_set: Optional[str] = None
    cache_dir: str = Field(default="./shared/runs", alias="CACHE_DIR")
    _prompt_config_cache: Optional[PromptConfig] = None

    
    def resolve_path(self, value: str | Path) -> Path:
        """Anchor a relative path on the repo root, never on the process cwd."""
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def resolve_model_kwargs(self) -> dict:
        kwargs = {
            self.max_tokens_param: self.max_output_tokens,
            "temperature": self.llm_temperature,
        }
        return {key: value for key, value in kwargs.items() if value is not None}

    @property
    def prompt_config(self) -> PromptConfig:
        """Get prompt configuration, loading from prompt_set if specified."""
        if self._prompt_config_cache is None:
            if self.prompt_set:
                self._prompt_config_cache = PromptConfig.from_set(self.prompt_set)
            else:
                self._prompt_config_cache = PromptConfig()
        return self._prompt_config_cache
    

settings = Settings()
