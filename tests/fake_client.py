"""A scripted stand-in for ``RateLimitOpenAIClient``."""

from types import SimpleNamespace


class FakeClient:
    """Replies with the scripted strings in order, then repeats the last one."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def chat_completion(self, *, model, messages, **kwargs):
        self.calls.append({"model": model, "messages": messages, "kwargs": kwargs})
        content = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
