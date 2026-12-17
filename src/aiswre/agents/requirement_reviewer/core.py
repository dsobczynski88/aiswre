"""Graph state and reply models for the Requirement Quality Reviewer."""

from typing import Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator

from aiswre.agents.shared.core import Requirement

CacheMode = Literal["off", "on", "reuse", "test"]


# ------------------------------------------------------------- model reply
#
# These mirror the Response Format in ``reviewer/system``. Only what the service
# cannot do without is required (the finding's id and its checks); everything
# else defaults, so a reply that leaves out a commentary field is still usable.


class RuleCheck(BaseModel):
    """One rule's verdict for one requirement (R2, R3, R5 to R9).

    Each rule also lists its own issues under a rule-specific key
    (``active_voice``, ``units``, ...). Those are kept as extra fields rather than
    declared, because the prompt's format and its examples spell them differently.
    """

    model_config = ConfigDict(extra="allow")

    status: Literal["pass", "fail"]
    explanation: str = ""

    @field_validator("status", mode="before")
    @classmethod
    def _lowercase_status(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class SplitRecommendation(BaseModel):
    needed: bool = False
    because: str = ""
    split_into: List[str] = Field(default_factory=list)


class RequirementFinding(BaseModel):
    requirement_id: str
    original: str = ""
    checks: Dict[str, RuleCheck]
    proposed_rewrite: str = ""
    split_recommendation: SplitRecommendation = Field(default_factory=SplitRecommendation)
    clarifying_questions: List[str] = Field(default_factory=list)


class ReviewMetadata(BaseModel):
    rules_applied: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)


class ComplianceSummary(BaseModel):
    total_requirements: Optional[int] = None
    pass_count: int = 0
    fail_count: int = 0
    issues_by_rule: Dict[str, int] = Field(default_factory=dict)


class ReviewResponse(BaseModel):
    """The reviewer's whole reply: one finding per requirement in the request."""

    review_metadata: ReviewMetadata = Field(default_factory=ReviewMetadata)
    compliance_summary: ComplianceSummary = Field(default_factory=ComplianceSummary)
    requirements_review: List[RequirementFinding]


# -------------------------------------------------------------- graph state


class RequirementReviewState(TypedDict, total=False):
    # Already validated by the API, so the service puts the typed object here.
    requirement: Optional[Requirement]

    # Run settings copied in by the service. A key that is not declared here is
    # dropped by LangGraph, so every field a node reads must be listed.
    cache_mode: CacheMode
    parse_retry_max: int
    enable_split: bool

    # Set by the validation gate when the item is skipped instead of reviewed.
    review_status: Literal["skipped"]
    skip_reason: Optional[str]
    missing_fields: List[str]

    review: Optional[ReviewResponse]
