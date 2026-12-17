"""Validation gate, router and ReviewerNode for the requirement reviewer."""

import json

from aiswre.agents.requirement_reviewer.core import ReviewResponse
from aiswre.agents.requirement_reviewer.nodes import (
    ReviewerNode,
    make_reviewer_node,
    route_after_gate,
    validate_inputs,
    validation_gate,
)
import aiswre.jobs as jobs_module
from aiswre.agents.shared.core import Requirement
from aiswre.core.cache import ReviewCacheManager
from aiswre.core.config import PromptConfig
from aiswre.jobs import review_requirement, set_reviewer_node
from tests.fake_client import FakeClient

REQ = Requirement(req_id="REQ-1", project="Pump", text="The pump shall stop within 2 seconds.")

REPLY = json.dumps(
    {
        "review_metadata": {"rules_applied": ["R2"], "assumptions": []},
        "compliance_summary": {"total_requirements": 1, "pass_count": 1, "fail_count": 0, "issues_by_rule": {}},
        "requirements_review": [
            {
                "requirement_id": "REQ-1",
                "original": REQ.text,
                "checks": {"R2": {"status": "pass", "explanation": ""}},
                "proposed_rewrite": REQ.text,
            }
        ],
    }
)


# --- gate and router -------------------------------------------------------------


def test_validate_inputs_names_the_missing_requirement():
    assert validate_inputs({}) == ["requirement"]
    assert validate_inputs({"requirement": None}) == ["requirement"]
    assert validate_inputs({"requirement": REQ}) == []


def test_gate_marks_a_missing_requirement_as_skipped():
    update = validation_gate({})

    assert update["review_status"] == "skipped"
    assert update["missing_fields"] == ["requirement"]
    assert "requirement" in update["skip_reason"]


def test_gate_changes_nothing_when_the_input_is_present():
    assert validation_gate({"requirement": REQ}) == {}


def test_router_ends_a_skipped_item_and_reviews_the_rest():
    assert route_after_gate({"review_status": "skipped"}) == "end"
    assert route_after_gate({"requirement": REQ}) == "reviewer"


# --- ReviewerNode ------------------------------------------------------------------


async def test_reviewer_returns_a_typed_review():
    client = FakeClient(REPLY)
    node = make_reviewer_node(client, "fake-model", {"temperature": 0}, PromptConfig())

    update = await node({"requirement": REQ})

    assert isinstance(update["review"], ReviewResponse)
    assert update["review"].requirements_review[0].requirement_id == "REQ-1"


async def test_the_model_is_sent_the_requirement_and_the_split_setting():
    client = FakeClient(REPLY)
    node = make_reviewer_node(client, "fake-model", None, PromptConfig())

    await node({"requirement": REQ, "enable_split": False})

    system, user = client.calls[0]["messages"]
    assert "Senior Requirements Quality Analyst" in system["content"]
    assert "REQ-1: The pump shall stop within 2 seconds." in user["content"]
    assert "(true|false): false\n" in user["content"]


async def test_split_defaults_to_true_when_the_state_does_not_say():
    client = FakeClient(REPLY)
    node = make_reviewer_node(client, "fake-model", None, PromptConfig())

    await node({"requirement": REQ})

    assert "(true|false): true\n" in client.calls[0]["messages"][1]["content"]


async def test_reviewer_skips_without_a_requirement():
    client = FakeClient(REPLY)
    node = make_reviewer_node(client, "fake-model", None, PromptConfig())

    assert isinstance(node, ReviewerNode)
    assert await node({}) == {"review": None}
    assert client.calls == []


async def test_an_unusable_reply_leaves_the_review_empty():
    node = make_reviewer_node(FakeClient("Sorry, I can't."), "fake-model", None, PromptConfig())

    assert await node({"requirement": REQ}) == {"review": None}


async def test_a_reply_that_breaks_the_model_is_retried_when_asked():
    bad = '{"requirements_review": [{"requirement_id": "REQ-1"}]}'  # no checks
    client = FakeClient(bad, REPLY)
    node = make_reviewer_node(client, "fake-model", None, PromptConfig())

    update = await node({"requirement": REQ, "parse_retry_max": 1})

    assert update["review"] is not None
    assert len(client.calls) == 2


async def test_review_requirement_reuses_a_cached_review(tmp_path):
    client = FakeClient(REPLY)
    node = make_reviewer_node(
        client,
        "fake-model",
        None,
        PromptConfig(),
        cache_manager=ReviewCacheManager(tmp_path / "cache"),
    )
    previous = jobs_module._reviewer_node
    set_reviewer_node(node)
    try:
        first = await review_requirement(REQ, thread_id="job-0000")
        second = await review_requirement(REQ, thread_id="job-0001")
    finally:
        set_reviewer_node(previous)

    assert first == second
    assert first["requirements_review"][0]["requirement_id"] == "REQ-1"
    assert len(client.calls) == 1
