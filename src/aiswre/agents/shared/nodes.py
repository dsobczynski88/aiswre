"""Node base classes: one LLM call per invocation, parsed and failing soft."""

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

import json_repair
from pydantic import BaseModel, ValidationError

from aiswre.core.cache import ReviewCacheManager
from aiswre.utils import extract_prompt_version, render_prompt

logger = logging.getLogger(__name__)

MAX_PARSE_RETRIES = 3


class CacheRequiredError(RuntimeError):
    """Cache mode "test" needed an LLM call. Replay must be fully offline."""

    def __init__(self, node_name: str, entity_id: Optional[str] = None):
        self.node_name = node_name
        self.entity_id = entity_id
        super().__init__(f"test-mode cache miss for node {node_name!r} (entity {entity_id})")

_FENCE = re.compile(r"```[\w-]*\s*(.*?)```", re.DOTALL)
_CLOSER = {"{": "}", "[": "]"}


def _strip_fence(text: str) -> str:
    """Return the body of the first markdown code fence, or the text unchanged."""
    match = _FENCE.search(text)
    return match.group(1) if match else text


def _matching_slice(text: str) -> Optional[str]:
    """Slice from the first ``{`` or ``[`` to its matching closer.

    Brackets inside JSON strings are ignored, so ``{"a": "}"}`` is one object.
    Returns None when there is no opener or the brackets never balance.
    """
    start = next((i for i, ch in enumerate(text) if ch in _CLOSER), None)
    if start is None:
        return None

    expected: list[str] = []
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in _CLOSER:
            expected.append(_CLOSER[ch])
        elif ch in ("}", "]"):
            if not expected or ch != expected.pop():
                return None  # a closer that does not match its opener
            if not expected:
                return text[start : i + 1]
    return None


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _extract_json(text: Optional[str]) -> Optional[str]:
    """Pull one JSON value out of a model reply, or return None.

    Models wrap JSON in markdown fences and sometimes add a sentence after it.
    The steps are: strip a fence, slice from the first ``{``/``[`` to its
    matching closer, and if that slice is still not valid JSON give
    ``json_repair`` exactly one attempt (it fixes trailing commas, a missing
    closing bracket, single quotes, and similar).
    """
    if not text or not text.strip():
        return None

    body = _strip_fence(text)
    candidate = _matching_slice(body)
    if candidate is not None and _is_json(candidate):
        return candidate

    # Either the brackets never balanced (a truncated reply) or the slice is not
    # valid JSON. Repair from the first opener so leading prose is not repaired in.
    opener = next((i for i, ch in enumerate(body) if ch in _CLOSER), None)
    if opener is None:
        return None
    return json_repair.repair_json(candidate or body[opener:]) or None


class StandardLLMNode(ABC):
    """One LLM call per invocation. Subclasses say what to read, send and write back.

    The recipe in ``__call__`` is fixed:

    1. ``_validate_state``: if false, return ``_get_skip_response()``; no LLM call.
    2. Cache read, when this node has an entity id and the mode allows it.
    3. ``_build_payload``: what the model is sent.
    4. LLM call, then parse and validate with ``response_model``. A reply that does
       not parse is retried up to ``parse_retry_max`` times (from state, 0 to 3).
    5. Cache write of a parsed reply, for modes ``on``, ``reuse``, and ``off``.
    6. ``_format_response(parsed, state)``: the graph state update.

    ``cache_mode`` defaults to ``on``. ``on`` and ``reuse`` both read the newest
    entry. ``off`` reads only files this run already wrote. ``test`` reads, and
    a miss raises ``CacheRequiredError`` before the LLM call.

    Failing soft: missing inputs and an unparseable reply both return the skip
    response instead of raising. A transport error (after the client's own retries)
    is not swallowed here: it propagates, so the batch loop can record the item as
    failed.

    One instance serves every concurrent branch, so per-call data is passed as
    arguments and never stored on ``self``.
    """

    def __init__(
        self,
        client: Any,
        model: str,
        response_model: type[BaseModel],
        system_prompt: str,
        model_kwargs: Optional[dict] = None,
        prompt_version: str = "",
        prompt_set: Optional[str] = None,
        user_template: Optional[str] = None,
        cache_manager: Optional[ReviewCacheManager] = None,
    ):
        self.client = client
        self.model = model
        self.response_model = response_model
        self.system_prompt = system_prompt
        self.model_kwargs = dict(model_kwargs or {})
        self.prompt_version = prompt_version
        self.prompt_set = prompt_set
        self.user_template = user_template
        self.cache_manager = cache_manager

    # ---------------------------------------------------------------- hooks

    @abstractmethod
    def _validate_state(self, state: Any) -> bool:
        """True when the state holds everything this node needs."""

    @abstractmethod
    def _build_payload(self, state: Any) -> Any:
        """The data sent to the model, as something ``json.dumps`` can write."""

    @abstractmethod
    def _format_response(self, parsed: Any, state: Any) -> Any:
        """Turn the validated reply into the state update."""

    def _get_skip_response(self) -> Any:
        """The state update when the node is skipped. Usually ``{}``."""
        return {}

    def _get_cache_entity_id(self, state: Any) -> Optional[str]:
        """Cache partition, such as ``req_id@project``. None disables caching."""
        return None

    def _get_cache_node_name(self, state: Any = None) -> str:
        """Node part of the cache key. Override when one class serves several logical nodes."""
        return type(self).__name__.lower()

    # ----------------------------------------------------------------- cache

    @staticmethod
    def _mode(state: Any) -> str:
        return (state or {}).get("cache_mode", "on")

    def _cache_read_allowed(self) -> bool:
        return self.cache_manager is not None and bool(self.prompt_version)

    def _cache_write_allowed(self, state: Any) -> bool:
        if self.cache_manager is None or not self.prompt_version:
            return False
        return self._mode(state) in ("off", "on", "reuse")

    def _same_run_only(self, state: Any) -> bool:
        return self._mode(state) == "off"

    @staticmethod
    def _usage(result: Any) -> tuple[int, int]:
        usage = getattr(result, "usage", None)
        return (
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
        )

    # ----------------------------------------------------------------- call

    @property
    def node_name(self) -> str:
        return type(self).__name__

    async def __call__(self, state: Any) -> Any:
        if not self._validate_state(state):
            logger.debug("%s: skipping, validation failed", self.node_name)
            return self._get_skip_response()

        node_name = self._get_cache_node_name(state)
        entity_id = self._get_cache_entity_id(state)
        if entity_id and self._cache_read_allowed():
            cached = await self.cache_manager.get(
                entity_id,
                node_name,
                self.prompt_version,
                self.prompt_set,
                same_run_only=self._same_run_only(state),
            )
            if cached is not None:
                try:
                    parsed = self.response_model.model_validate(cached["result"])
                except (ValidationError, KeyError, TypeError) as exc:
                    logger.warning("%s: cached entry no longer validates, recomputing — %s", self.node_name, exc)
                else:
                    return self._format_response(parsed, state)

        if self._mode(state) == "test":
            raise CacheRequiredError(node_name, entity_id)

        messages = self._build_messages(self._build_payload(state))
        parsed, result = await self._call_and_parse(messages, self._parse_retry_max(state))
        if parsed is None:
            logger.warning("%s: no valid reply, skipping", self.node_name)
            return self._get_skip_response()

        if entity_id and self._cache_write_allowed(state):
            prompt_tokens, completion_tokens = self._usage(result)
            await self.cache_manager.set(
                entity_id=entity_id,
                node_name=node_name,
                prompt_version=self.prompt_version,
                result_dict=parsed.model_dump(),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=self.model,
                prompt_set=self.prompt_set,
            )
        return self._format_response(parsed, state)

    def _build_messages(self, payload: Any) -> list[dict]:
        """System prompt, then the user message.

        With a ``user_template`` the payload (a dict) fills its variables; without
        one the payload is sent as JSON.
        """
        if self.user_template:
            user_content = render_prompt(self.user_template, **payload)
        else:
            user_content = json.dumps(payload, ensure_ascii=False)
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _parse_retry_max(state: Any) -> int:
        try:
            value = int((state or {}).get("parse_retry_max", 0))
        except (TypeError, ValueError):
            return 0
        return max(0, min(MAX_PARSE_RETRIES, value))

    async def _call_and_parse(self, messages: list[dict], retries: int) -> tuple[Optional[BaseModel], Any]:
        result = None
        for attempt in range(1 + retries):
            result = await self.client.chat_completion(
                model=self.model, messages=messages, **self.model_kwargs
            )
            parsed = self._parse_llm_response(result)
            if parsed is not None:
                return parsed, result
            if attempt < retries:
                logger.warning("%s: parse failed, retry %d/%d", self.node_name, attempt + 1, retries)
        return None, result

    def _parse_llm_response(self, result: Any) -> Optional[BaseModel]:
        """First choice that extracts, parses and validates; None if none does."""
        for choice in result.choices:
            content = choice.message.content
            extracted = _extract_json(content)
            if extracted is None:
                logger.warning("%s: no JSON found in reply", self.node_name)
                continue
            try:
                return self.response_model.model_validate_json(extracted)
            except ValidationError as exc:
                logger.warning("%s: reply failed validation: %s", self.node_name, exc.errors(include_input=False))
        return None



def build_llm_node(
    node_cls: type[StandardLLMNode],
    *,
    client: Any,
    model: str,
    response_model: type[BaseModel],
    system_template: str,
    user_template: Optional[str] = None,
    model_kwargs: Optional[dict] = None,
    prompt_set: Optional[str] = None,
    template_vars: Optional[dict] = None,
    cache_manager: Optional[ReviewCacheManager] = None,
) -> StandardLLMNode:
    """Build a node from template paths.

    The system template is rendered once here, with ``template_vars``. The user
    template, if any, is rendered per call by the node. ``prompt_version`` is the
    shared folder version, or ``"{system}+{user}"`` when the two folders differ,
    so bumping either folder changes the cache key.
    """
    return node_cls(
        client,
        model,
        response_model,
        render_prompt(system_template, **(template_vars or {})),
        model_kwargs=model_kwargs,
        prompt_version=_cache_prompt_version(system_template, user_template),
        prompt_set=prompt_set,
        user_template=user_template,
        cache_manager=cache_manager,
    )


def _cache_prompt_version(system_template: str, user_template: Optional[str]) -> str:
    """The version half of the cache key for a system prompt and an optional user prompt."""
    system_version = extract_prompt_version(system_template)
    if user_template is None:
        return system_version
    user_version = extract_prompt_version(user_template)
    if user_version == system_version:
        return system_version
    return f"{system_version}+{user_version}"
