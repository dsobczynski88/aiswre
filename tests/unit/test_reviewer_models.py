"""The reviewer's reply models accept what the prompt asks for."""

import pytest
from pydantic import ValidationError

from aiswre.agents.requirement_reviewer.core import ReviewResponse

FULL_REPLY = """
{
  "review_metadata": {"rules_applied": ["R2", "R3"], "assumptions": ["SI units"]},
  "compliance_summary": {
    "total_requirements": 1, "pass_count": 0, "fail_count": 1,
    "issues_by_rule": {"R2": 1, "R3": 0}
  },
  "requirements_review": [{
    "requirement_id": "REQ-001",
    "original": "Data shall be encrypted by the system.",
    "checks": {
      "R2": {"status": "fail", "active_voice": ["passive"], "explanation": "Use active voice."},
      "R3": {"status": "pass", "explanation": ""}
    },
    "proposed_rewrite": "The <SOI> shall encrypt the Data.",
    "split_recommendation": {"needed": false, "because": "Single action.", "split_into": []},
    "clarifying_questions": ["Which cipher?"]
  }]
}
"""


def test_a_full_reply_parses():
    review = ReviewResponse.model_validate_json(FULL_REPLY)
    finding = review.requirements_review[0]

    assert finding.requirement_id == "REQ-001"
    assert finding.checks["R2"].status == "fail"
    assert finding.split_recommendation.needed is False
    assert review.compliance_summary.fail_count == 1


def test_rule_specific_issue_lists_are_kept_whatever_their_spelling():
    review = ReviewResponse.model_validate_json(FULL_REPLY)

    assert review.requirements_review[0].checks["R2"].model_extra == {"active_voice": ["passive"]}


def test_status_is_case_insensitive():
    reply = '{"requirements_review": [{"requirement_id": "R", "checks": {"R2": {"status": " FAIL "}}}]}'
    review = ReviewResponse.model_validate_json(reply)

    assert review.requirements_review[0].checks["R2"].status == "fail"


def test_commentary_fields_default_when_left_out():
    reply = '{"requirements_review": [{"requirement_id": "R", "checks": {"R2": {"status": "pass"}}}]}'
    review = ReviewResponse.model_validate_json(reply)
    finding = review.requirements_review[0]

    assert finding.proposed_rewrite == ""
    assert finding.clarifying_questions == []
    assert finding.split_recommendation.needed is False
    assert review.compliance_summary.pass_count == 0


@pytest.mark.parametrize(
    "reply",
    [
        "{}",  # no findings at all
        '{"requirements_review": [{"checks": {}}]}',  # finding without an id
        '{"requirements_review": [{"requirement_id": "R"}]}',  # finding without checks
        '{"requirements_review": [{"requirement_id": "R", "checks": {"R2": {"status": "maybe"}}}]}',
    ],
)
def test_a_reply_missing_what_the_service_needs_is_rejected(reply):
    with pytest.raises(ValidationError):
        ReviewResponse.model_validate_json(reply)
