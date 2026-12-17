import json

import pytest
from pydantic import BaseModel

from aiswre.agents.requirement_reviewer.nodes import ReviewerNode, make_reviewer_node
from aiswre.agents.shared.nodes import CacheRequiredError, StandardLLMNode, _extract_json, build_llm_node
from aiswre.core.cache import ReviewCacheManager
from aiswre.core.config import PromptConfig
from aiswre.core.run_context import clear_current_run, start_new_run
from aiswre.utils import extract_prompt_version
from tests.fake_client import FakeClient

# --- _extract_json ---------------------------------------------------------------


def test_plain_object_is_returned_unchanged():
    assert _extract_json('{"a": 1}') == '{"a": 1}'


def test_markdown_fence_is_stripped():
    assert json.loads(_extract_json('```json\n{"a": 1}\n```')) == {"a": 1}


def test_fence_without_language_tag():
    assert json.loads(_extract_json('```\n{"a": 1}\n```')) == {"a": 1}


def test_trailing_text_after_the_object_is_dropped():
    reply = '{"a": 1}\n\nLet me know if you want changes.'
    assert json.loads(_extract_json(reply)) == {"a": 1}


def test_leading_prose_is_dropped():
    assert json.loads(_extract_json('Here is the review:\n{"a": 1}')) == {"a": 1}


def test_fence_with_prose_around_it():
    reply = 'Sure.\n```json\n{"a": [1, 2]}\n```\nDone.'
    assert json.loads(_extract_json(reply)) == {"a": [1, 2]}


def test_top_level_array_is_supported():
    assert json.loads(_extract_json('Result: [{"a": 1}, {"a": 2}] thanks')) == [{"a": 1}, {"a": 2}]


def test_brackets_inside_strings_do_not_end_the_object():
    reply = '{"note": "use } and ] and { carefully", "n": 1} trailing }'
    assert json.loads(_extract_json(reply)) == {"note": "use } and ] and { carefully", "n": 1}


def test_escaped_quotes_inside_strings_are_handled():
    reply = r'{"q": "she said \"}\" loudly"} tail'
    assert json.loads(_extract_json(reply)) == {"q": 'she said "}" loudly'}


def test_nested_objects_match_the_outer_closer():
    reply = '{"a": {"b": {"c": [1, {"d": 2}]}}} extra {"ignored": true}'
    assert json.loads(_extract_json(reply)) == {"a": {"b": {"c": [1, {"d": 2}]}}}


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"a": 1,}', {"a": 1}),  # trailing comma
        ("{'a': 1}", {"a": 1}),  # single quotes
        ('{"a": [1, 2', {"a": [1, 2]}),  # truncated: missing closers
    ],
)
def test_one_repair_attempt_fixes_common_model_mistakes(reply, expected):
    assert json.loads(_extract_json(reply)) == expected


@pytest.mark.parametrize("reply", [None, "", "   ", "no json here at all", "```\nplain text\n```"])
def test_replies_with_no_json_return_none(reply):
    assert _extract_json(reply) is None


# --- StandardLLMNode ---------------------------------------------------------------


class _Summary(BaseModel):
    word: str
    count: int


class _SummaryNode(StandardLLMNode):
    def _validate_state(self, state):
        return state.get("text") is not None

    def _build_payload(self, state):
        return {"text": state["text"]}

    def _format_response(self, parsed, state):
        return {"summary": parsed, "echo": state["text"]}

    def _get_skip_response(self):
        return {"summary": None}


GOOD = '{"word": "pump", "count": 2}'


def make_node(client, **kwargs) -> _SummaryNode:
    return _SummaryNode(client, "fake-model", _Summary, "You summarise.", **kwargs)


async def test_valid_reply_becomes_a_typed_state_update():
    client = FakeClient(GOOD)
    update = await make_node(client)({"text": "The pump shall stop."})

    assert update == {"summary": _Summary(word="pump", count=2), "echo": "The pump shall stop."}
    assert len(client.calls) == 1


async def test_invalid_state_skips_without_calling_the_llm():
    client = FakeClient(GOOD)
    update = await make_node(client)({})

    assert update == {"summary": None}
    assert client.calls == []


async def test_default_skip_response_is_an_empty_update():
    class _Minimal(_SummaryNode):
        _get_skip_response = StandardLLMNode._get_skip_response

    assert await _Minimal(FakeClient(GOOD), "m", _Summary, "s")({}) == {}


async def test_unparseable_reply_fails_soft():
    client = FakeClient("I cannot help with that.")
    update = await make_node(client)({"text": "x"})

    assert update == {"summary": None}
    assert len(client.calls) == 1


async def test_reply_that_fails_validation_fails_soft():
    client = FakeClient('{"word": "pump"}')  # count is missing
    assert await make_node(client)({"text": "x"}) == {"summary": None}


async def test_parse_retry_recovers_on_the_second_attempt():
    client = FakeClient("not json", GOOD)
    update = await make_node(client)({"text": "x", "parse_retry_max": 1})

    assert update["summary"] == _Summary(word="pump", count=2)
    assert len(client.calls) == 2


async def test_without_parse_retry_a_bad_reply_is_not_retried():
    client = FakeClient("not json", GOOD)
    update = await make_node(client)({"text": "x"})

    assert update == {"summary": None}
    assert len(client.calls) == 1


@pytest.mark.parametrize("requested, expected_calls", [(2, 3), (99, 4), (-5, 1), ("abc", 1), (None, 1)])
async def test_parse_retry_max_is_clamped_to_0_through_3(requested, expected_calls):
    client = FakeClient("not json")
    await make_node(client)({"text": "x", "parse_retry_max": requested})

    assert len(client.calls) == expected_calls


async def test_model_kwargs_and_prompt_reach_the_client():
    client = FakeClient(GOOD)
    node = make_node(client, model_kwargs={"temperature": 0, "max_tokens": 50})
    await node({"text": "hello"})

    call = client.calls[0]
    assert call["model"] == "fake-model"
    assert call["kwargs"] == {"temperature": 0, "max_tokens": 50}
    assert call["messages"][0] == {"role": "system", "content": "You summarise."}
    assert json.loads(call["messages"][1]["content"]) == {"text": "hello"}


async def test_user_template_is_rendered_with_the_payload():
    class _Templated(_SummaryNode):
        def _build_payload(self, state):
            return {"requirements": "REQ-1: The pump shall stop.", "enable_split": False}

    client = FakeClient(GOOD)
    node = _Templated(client, "m", _Summary, "sys", user_template="reviewer/user/v1.1.0/template.jinja2")
    await node({"text": "x"})

    system, user = client.calls[0]["messages"]
    assert system == {"role": "system", "content": "sys"}
    assert "REQ-1: The pump shall stop." in user["content"]
    assert "{{requirements}}" not in user["content"]


async def test_user_template_with_a_missing_variable_raises():
    class _Incomplete(_SummaryNode):
        def _build_payload(self, state):
            return {"enable_split": True}

    node = _Incomplete(FakeClient(GOOD), "m", _Summary, "sys", user_template="reviewer/user/v1.1.0/template.jinja2")
    with pytest.raises(Exception, match="requirements"):
        await node({"text": "x"})


async def test_transport_errors_are_not_swallowed():
    class _Down:
        async def chat_completion(self, **kwargs):
            raise ConnectionError("provider down")

    with pytest.raises(ConnectionError):
        await make_node(_Down())({"text": "x"})


async def test_concurrent_calls_on_one_node_do_not_share_state():
    import asyncio

    client = FakeClient(GOOD)
    node = make_node(client)
    results = await asyncio.gather(*(node({"text": f"t{i}"}) for i in range(5)))

    assert [r["echo"] for r in results] == [f"t{i}" for i in range(5)]


def test_base_class_cannot_be_instantiated_without_the_hooks():
    with pytest.raises(TypeError):
        StandardLLMNode(FakeClient(GOOD), "m", _Summary, "s")


# --- cache -----------------------------------------------------------------------


class CachedSummary(_SummaryNode):
    def _get_cache_entity_id(self, state):
        return "REQ-1"


def make_cached(client, cache, **kwargs) -> CachedSummary:
    kwargs.setdefault("prompt_version", "v1.0.0")
    kwargs.setdefault("prompt_set", "setA")
    return CachedSummary(
        client, "fake-model", _Summary, "You summarise.", cache_manager=cache, **kwargs
    )


def _files(cache: ReviewCacheManager) -> list:
    return list(cache.cache_dir.rglob("*.json"))


async def test_on_reuses_the_newest_entry_and_skips_the_model(tmp_path):
    cache = ReviewCacheManager(tmp_path / "cache")
    client = FakeClient(GOOD)
    node = make_cached(client, cache)

    first = await node({"text": "The pump shall stop."})
    second = await node({"text": "The pump shall stop."})

    assert first == second == {"summary": _Summary(word="pump", count=2), "echo": "The pump shall stop."}
    assert len(client.calls) == 1
    assert len(_files(cache)) == 1
    stored = _files(cache)[0].read_text(encoding="utf-8")
    assert '"prompt_tokens": 0' in stored


async def test_a_new_prompt_version_misses(tmp_path):
    cache = ReviewCacheManager(tmp_path / "cache")
    client = FakeClient(GOOD)
    await make_cached(client, cache, prompt_version="v1.0.0")({"text": "x"})
    await make_cached(client, cache, prompt_version="v1.1.0")({"text": "x"})

    assert len(client.calls) == 2


async def test_reuse_reuses_the_newest_entry(tmp_path):
    cache = ReviewCacheManager(tmp_path / "cache")
    client = FakeClient(GOOD)
    node = make_cached(client, cache)

    await node({"text": "x", "cache_mode": "reuse"})
    await node({"text": "x", "cache_mode": "reuse"})

    assert len(client.calls) == 1
    assert len(_files(cache)) == 1


async def test_off_misses_a_previous_run_and_hits_this_run(tmp_path):
    cache = ReviewCacheManager(tmp_path / "cache")
    client = FakeClient(GOOD)
    node = make_cached(client, cache)
    clear_current_run()
    try:
        start_new_run(tmp_path / "logs")
        await node({"text": "x", "cache_mode": "off"})
        start_new_run(tmp_path / "logs")
        await node({"text": "x", "cache_mode": "off"})
        assert len(client.calls) == 2
        await node({"text": "x", "cache_mode": "off"})
        assert len(client.calls) == 2
    finally:
        clear_current_run()


async def test_test_mode_miss_raises_and_writes_nothing(tmp_path):
    cache = ReviewCacheManager(tmp_path / "cache")
    client = FakeClient(GOOD)
    node = make_cached(client, cache)

    with pytest.raises(CacheRequiredError):
        await node({"text": "x", "cache_mode": "test"})

    assert client.calls == []
    assert _files(cache) == []


async def test_a_skip_writes_nothing(tmp_path):
    cache = ReviewCacheManager(tmp_path / "cache")
    skipped = FakeClient(GOOD)
    await make_cached(skipped, cache)({})
    unparsed = FakeClient("not json")
    await make_cached(unparsed, cache)({"text": "x"})

    assert skipped.calls == []
    assert len(unparsed.calls) == 1
    assert _files(cache) == []


async def test_a_cached_payload_that_fails_validation_calls_the_model_once(tmp_path):
    cache = ReviewCacheManager(tmp_path / "cache")
    client = FakeClient(GOOD)
    node = make_cached(client, cache)
    await cache.set(
        entity_id="REQ-1",
        node_name=node._get_cache_node_name(),
        prompt_version=node.prompt_version,
        result_dict={"word": "pump"},
        prompt_tokens=0,
        completion_tokens=0,
        model="fake",
        prompt_set="setA",
    )

    update = await node({"text": "x"})

    assert update["summary"] == _Summary(word="pump", count=2)
    assert len(client.calls) == 1


# --- factories -------------------------------------------------------------------

@pytest.mark.parametrize(
    "path, expected",
    [
        ("reviewer/system/v1.1.0/template.jinja2", "v1.1.0"),
        ("reviewer/system/icnet-v2.0.1/template.jinja2", "icnet-v2.0.1"),
        ("reviewer/system/latest/template.jinja2", "default"),
    ],
)
def test_prompt_version_comes_from_the_template_path(path, expected):
    assert extract_prompt_version(path) == expected


def test_build_llm_node_renders_the_system_template_once_and_sets_the_version():
    node = build_llm_node(
        _SummaryNode,
        client=FakeClient(GOOD),
        model="m",
        response_model=_Summary,
        system_template="reviewer/system/v1.1.0/template.jinja2",
        user_template="reviewer/user/v1.1.0/template.jinja2",
        prompt_set="some_set",
    )

    assert node.prompt_version == "v1.1.0"
    assert node.prompt_set == "some_set"
    assert node.user_template == "reviewer/user/v1.1.0/template.jinja2"
    assert node.system_prompt.strip()


def test_prompt_version_joins_system_and_user_when_they_differ():
    node = build_llm_node(
        _SummaryNode,
        client=FakeClient(GOOD),
        model="m",
        response_model=_Summary,
        system_template="reviewer/system/v1.2.0/template.jinja2",
        user_template="reviewer/user/v1.1.0/template.jinja2",
    )

    assert node.prompt_version == "v1.2.0+v1.1.0"


def test_make_reviewer_node_uses_the_prompt_config_templates():
    config = PromptConfig()
    node = make_reviewer_node(FakeClient(GOOD), "m", {"temperature": 0}, config, _Summary)

    assert isinstance(node, ReviewerNode)
    assert node.user_template == config.reviewer_user
    assert node.prompt_version == extract_prompt_version(config.reviewer_system)
    assert node.model_kwargs == {"temperature": 0}
