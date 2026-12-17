from aiolimiter import AsyncLimiter
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from aiswre.core.config import Settings


def estimate_tokens(messages: list[dict]) -> int:
    """Rough prompt size at ~4 characters per token; close enough for rate limiting."""
    return sum(len(str(message.get("content", ""))) for message in messages) // 4


class RateLimitOpenAIClient:
    """One instance per process, shared by every node, so the limiter sees all traffic.

    Proactive limiting is done here; retries (429, 5xx, timeouts, connection errors,
    honouring Retry-After) are left to the SDK. Retried requests do not pass back
    through the limiter.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        max_requests_per_minute: int = 500,
        max_tokens_per_minute: int = 100_000,
        max_retries: int = 3,
    ):
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=max_retries)
        self._request_limiter = AsyncLimiter(max_requests_per_minute, 60)
        self._token_limiter = AsyncLimiter(max_tokens_per_minute, 60)

    @classmethod
    def from_settings(cls, settings: Settings) -> "RateLimitOpenAIClient":
        return cls(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            max_requests_per_minute=settings.max_requests_per_minute,
            max_tokens_per_minute=settings.max_tokens_per_minute,
        )

    async def _acquire(self, tokens: int) -> None:
        await self._request_limiter.acquire()
        # acquire() rejects amounts above max_rate; capping lets an oversized request
        # through once the whole budget is free instead of raising.
        await self._token_limiter.acquire(min(tokens, self._token_limiter.max_rate))

    async def chat_completion(self, model: str, messages: list[dict], **kwargs) -> ChatCompletion:
        await self._acquire(estimate_tokens(messages))
        return await self._client.chat.completions.create(model=model, messages=messages, **kwargs)
