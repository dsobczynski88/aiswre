"""Deterministic input steps and the LLM node for the requirement reviewer."""

from typing import Any, List, Optional

from pydantic import BaseModel

from aiswre.agents.shared.nodes import StandardLLMNode, build_llm_node
from aiswre.core.cache import ReviewCacheManager
from aiswre.core.config import PromptConfig

from .core import RequirementReviewState, ReviewResponse

# ------------------------------------------------------------ deterministic


def validate_inputs(state: RequirementReviewState) -> List[str]:
    """Names of the missing or unusable inputs; an empty list means proceed."""
    return [] if state.get("requirement") is not None else ["requirement"]


def validation_gate(state: RequirementReviewState) -> dict:
    """Mark the item skipped when inputs are missing; otherwise change nothing."""
    missing = validate_inputs(state)
    if missing:
        return {
            "review_status": "skipped",
            "skip_reason": f"missing or invalid input: {', '.join(missing)}",
            "missing_fields": missing,
        }
    return {}


def route_after_gate(state: RequirementReviewState) -> str:
    return "end" if state.get("review_status") == "skipped" else "reviewer"


# ---------------------------------------------------------------- LLM node


def _req_key(state: Any) -> Optional[str]:
    """Cache entity id: req_id + project, because req_id alone is not unique."""
    requirement = state.get("requirement")
    return requirement.key if requirement is not None else None


class ReviewerNode(StandardLLMNode):
    """Reviews one requirement per call."""

    def _validate_state(self, state):
        return state.get("requirement") is not None

    def _get_cache_entity_id(self, state):
        return _req_key(state)

    def _build_payload(self, state):
        requirement = state["requirement"]
        return {
            "requirements": f"{requirement.req_id}: {requirement.text}",
            "enable_split": state.get("enable_split", True),
        }

    def _format_response(self, parsed, state):
        return {"review": parsed}

    def _get_skip_response(self):
        return {"review": None}


def make_reviewer_node(
    client: Any,
    model: str,
    model_kwargs: Optional[dict],
    prompt_config: PromptConfig,
    response_model: type[BaseModel] = ReviewResponse,
    cache_manager: Optional[ReviewCacheManager] = None,
) -> ReviewerNode:
    """The reviewer node for one prompt set, with its system and user templates."""
    return build_llm_node(
        ReviewerNode,
        client=client,
        model=model,
        response_model=response_model,
        system_template=prompt_config.reviewer_system,
        user_template=prompt_config.reviewer_user,
        model_kwargs=model_kwargs,
        prompt_set=prompt_config.set_name,
        cache_manager=cache_manager,
    )
