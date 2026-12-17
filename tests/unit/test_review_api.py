import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

import aiswre.jobs as jobs_module
import aiswre.uploads as uploads_module
import app.app as app_module

API = "/api/v1"


class FakeReviewer:
    """Stands in for the LangGraph pipeline: records calls, can be slow or fail."""

    def __init__(self, delay: float = 0.0, fail_ids: frozenset[str] = frozenset()):
        self.delay = delay
        self.fail_ids = fail_ids
        self.thread_ids: list[str] = []
        self.active = 0
        self.peak = 0

    async def __call__(self, requirement, *, thread_id):
        self.thread_ids.append(thread_id)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
            if requirement.req_id in self.fail_ids:
                raise RuntimeError("secret provider detail https://llm.internal/v1")
            return {"reviewed": requirement.req_id}
        finally:
            self.active -= 1


def make_client(monkeypatch, reviewer: FakeReviewer, max_concurrent: int = 8) -> TestClient:
    monkeypatch.setattr(jobs_module, "review_requirement", reviewer)
    monkeypatch.setattr(app_module, "MAX_CONCURRENT_REVIEWS", max_concurrent)
    return TestClient(app_module.app)


def requirements_file(n: int = 3, **overrides) -> bytes:
    items = [
        {"req_id": f"REQ-{i}", "project": "P", "text": f"The system shall do thing {i}."}
        for i in range(1, n + 1)
    ]
    items[0].update(overrides)
    return json.dumps(items).encode("utf-8")


def submit(client: TestClient, body: bytes, filename: str = "reqs.json"):
    return client.post(
        f"{API}/requirements/review",
        files={"file": (filename, body, "application/json")},
    )


def jsonl(*lines) -> bytes:
    """Build a .jsonl body; dicts are dumped, strings are written as they are."""
    return "\n".join(l if isinstance(l, str) else json.dumps(l) for l in lines).encode("utf-8")


def req(req_id="REQ-1", project="P", text="The system shall do thing 1."):
    return {"req_id": req_id, "project": project, "text": text}


def wait_for_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"{API}/jobs/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} still running after {timeout}s")


def test_health(monkeypatch):
    with make_client(monkeypatch, FakeReviewer()) as client:
        assert client.get(f"{API}/health").json() == {"status": "ok"}


def test_routes_are_only_under_api_v1(monkeypatch):
    with make_client(monkeypatch, FakeReviewer()) as client:
        resp = client.post(
            "/requirements/review",
            files={"file": ("reqs.json", requirements_file(), "application/json")},
        )

    assert resp.status_code == 404


def test_submit_poll_completes_in_input_order(monkeypatch):
    reviewer = FakeReviewer()
    with make_client(monkeypatch, reviewer) as client:
        resp = submit(client, requirements_file(3))
        assert resp.status_code == 202
        assert resp.json()["total"] == 3

        job = wait_for_job(client, resp.json()["job_id"])

    assert job["status"] == "completed"
    assert (job["total"], job["completed"], job["failed"]) == (3, 3, 0)
    # Reviews are keyed by req_id@project, in input order.
    assert list(job["reviews"]) == ["REQ-1@P", "REQ-2@P", "REQ-3@P"]
    assert job["reviews"]["REQ-2@P"]["findings"] == {"reviewed": "REQ-2"}
    assert job["reviews"]["REQ-2@P"]["req_id"] == "REQ-2"
    assert job["reviews"]["REQ-2@P"]["project"] == "P"


def test_each_requirement_gets_its_own_thread_id(monkeypatch):
    reviewer = FakeReviewer()
    with make_client(monkeypatch, reviewer) as client:
        job_id = submit(client, requirements_file(3)).json()["job_id"]
        wait_for_job(client, job_id)

    assert sorted(reviewer.thread_ids) == [f"{job_id}-{i:04d}" for i in range(3)]


def test_one_failure_does_not_stop_the_job_and_hides_exception_text(monkeypatch):
    reviewer = FakeReviewer(fail_ids=frozenset({"REQ-2"}))
    with make_client(monkeypatch, reviewer) as client:
        job_id = submit(client, requirements_file(3)).json()["job_id"]
        job = wait_for_job(client, job_id)

    assert job["status"] == "completed"
    assert (job["completed"], job["failed"]) == (2, 1)
    failed = job["reviews"]["REQ-2@P"]
    assert failed["status"] == "failed"
    assert failed["error"] == f"Internal error. Quote job_id {job_id}."
    assert "llm.internal" not in json.dumps(job)


def test_job_fails_when_every_review_fails(monkeypatch):
    reviewer = FakeReviewer(fail_ids=frozenset({"REQ-1", "REQ-2"}))
    with make_client(monkeypatch, reviewer) as client:
        job = wait_for_job(client, submit(client, requirements_file(2)).json()["job_id"])

    assert job["status"] == "failed"


def test_concurrency_is_bounded(monkeypatch):
    reviewer = FakeReviewer(delay=0.05)
    with make_client(monkeypatch, reviewer, max_concurrent=2) as client:
        wait_for_job(client, submit(client, requirements_file(6)).json()["job_id"])

    assert reviewer.peak == 2


def test_cancel_running_job_then_cancel_again_conflicts(monkeypatch):
    with make_client(monkeypatch, FakeReviewer(delay=1.0)) as client:
        job_id = submit(client, requirements_file(3)).json()["job_id"]

        assert client.post(f"{API}/jobs/{job_id}/cancel").status_code == 200
        assert wait_for_job(client, job_id)["status"] == "cancelled"
        assert client.post(f"{API}/jobs/{job_id}/cancel").status_code == 409


def test_unknown_job_is_404(monkeypatch):
    with make_client(monkeypatch, FakeReviewer()) as client:
        assert client.get(f"{API}/jobs/nope").status_code == 404
        assert client.post(f"{API}/jobs/nope/cancel").status_code == 404


@pytest.mark.parametrize("req_id", ["../etc", "a..b", "a/b", "a\\b", ".hidden", "x" * 65])
def test_unsafe_req_ids_are_rejected(monkeypatch, req_id):
    with make_client(monkeypatch, FakeReviewer()) as client:
        resp = submit(client, requirements_file(1, req_id=req_id))

    # The only entry is invalid, so nothing usable remains and the upload is rejected.
    assert resp.status_code == 422
    assert resp.json()["detail"]["errors"][0].startswith("item 1: not uploaded, req_id:")


@pytest.mark.parametrize("project", ["../etc", "a/b", "a\\b", ".hidden", "x" * 65])
def test_unsafe_projects_are_rejected(monkeypatch, project):
    with make_client(monkeypatch, FakeReviewer()) as client:
        resp = submit(client, requirements_file(1, project=project))

    assert resp.status_code == 422
    assert resp.json()["detail"]["errors"][0].startswith("item 1: not uploaded, project:")


@pytest.mark.parametrize(
    "body, expected",
    [
        (requirements_file(1, text="x" * 5001), "item 1: not uploaded, text:"),
        (requirements_file(1, text="   "), "item 1: not uploaded, text:"),
        (requirements_file(1, priority="high"), "item 1: not uploaded, priority:"),
        (b"[]", "file contains no requirements"),
        (b'{"req_id": "1"}', "top level must be a JSON array"),
        (b"[{", "line 1, column 3:"),
    ],
)
def test_files_with_nothing_usable_are_rejected_before_any_review(monkeypatch, body, expected):
    reviewer = FakeReviewer()
    with make_client(monkeypatch, reviewer) as client:
        resp = submit(client, body)

    assert resp.status_code == 422
    assert resp.json()["detail"]["errors"][0].startswith(expected)
    assert reviewer.thread_ids == []


def test_too_many_requirements(monkeypatch):
    monkeypatch.setattr(uploads_module, "MAX_REQUIREMENTS", 2)
    with make_client(monkeypatch, FakeReviewer()) as client:
        resp = submit(client, requirements_file(3))

    assert resp.status_code == 422
    assert resp.json()["detail"]["errors"] == ["file has 3 requirements; the limit is 2"]


def test_oversized_file_is_413(monkeypatch):
    monkeypatch.setattr(app_module, "MAX_BYTES", 10)
    with make_client(monkeypatch, FakeReviewer()) as client:
        assert submit(client, requirements_file(1)).status_code == 413


def test_non_utf8_file_is_400(monkeypatch):
    with make_client(monkeypatch, FakeReviewer()) as client:
        assert submit(client, b"\xff\xfe\x00bad").status_code == 400


def test_utf8_bom_is_accepted(monkeypatch):
    with make_client(monkeypatch, FakeReviewer()) as client:
        resp = submit(client, b"\xef\xbb\xbf" + requirements_file(1))

    assert resp.status_code == 202


# --- partial uploads: bad entries are skipped with a warning -------------------


def test_invalid_entries_are_skipped_and_the_rest_reviewed(monkeypatch):
    body = json.dumps([req("REQ-1"), {"req_id": "REQ-2"}, req("REQ-3", text="   ")]).encode()
    reviewer = FakeReviewer()
    with make_client(monkeypatch, reviewer) as client:
        resp = submit(client, body)
        assert resp.status_code == 202
        data = resp.json()
        job = wait_for_job(client, data["job_id"])

    assert (data["total"], data["skipped_count"]) == (1, 2)
    assert data["warnings"][0].startswith("item 2: not uploaded, project:")
    assert data["warnings"][1].startswith("item 3: not uploaded, text:")
    assert list(job["reviews"]) == ["REQ-1@P"]
    assert len(reviewer.thread_ids) == 1
    # The same warnings stay visible when the client polls later.
    assert (job["skipped_count"], job["warnings"]) == (2, data["warnings"])


def test_warnings_are_capped_but_the_count_is_exact(monkeypatch):
    monkeypatch.setattr(uploads_module, "MAX_REPORTED_ERRORS", 2)
    body = json.dumps([req("REQ-1")] + [{"req_id": f"BAD-{i}"} for i in range(5)]).encode()
    with make_client(monkeypatch, FakeReviewer()) as client:
        data = submit(client, body).json()

    assert (data["total"], data["skipped_count"]) == (1, 5)
    assert len(data["warnings"]) == 2


def test_clean_upload_has_no_warnings(monkeypatch):
    with make_client(monkeypatch, FakeReviewer()) as client:
        data = submit(client, requirements_file(2)).json()

    assert (data["skipped_count"], data["warnings"]) == (0, [])


# --- identity: req_id + project ------------------------------------------------


def test_same_req_id_in_different_projects_are_both_reviewed(monkeypatch):
    body = json.dumps([req("REQ-1", "Login"), req("REQ-1", "Billing", "Print the invoice.")]).encode()
    with make_client(monkeypatch, FakeReviewer()) as client:
        data = submit(client, body).json()
        job = wait_for_job(client, data["job_id"])

    assert (data["total"], data["skipped_count"]) == (2, 0)
    assert list(job["reviews"]) == ["REQ-1@Login", "REQ-1@Billing"]


def test_exact_duplicate_is_skipped_with_its_own_warning(monkeypatch):
    body = json.dumps([req("REQ-1"), req("REQ-1")]).encode()
    with make_client(monkeypatch, FakeReviewer()) as client:
        data = submit(client, body).json()

    assert (data["total"], data["skipped_count"]) == (1, 1)
    assert data["warnings"] == ["item 2: not uploaded, exact duplicate of an earlier entry ('REQ-1@P')"]


def test_same_key_with_different_text_is_skipped_with_a_conflict_warning(monkeypatch):
    body = json.dumps([req("REQ-1"), req("REQ-1", text="The system shall do something else.")]).encode()
    with make_client(monkeypatch, FakeReviewer()) as client:
        data = submit(client, body).json()

    assert (data["total"], data["skipped_count"]) == (1, 1)
    assert data["warnings"] == [
        "item 2: not uploaded, 'REQ-1@P' was already used by an earlier entry with different text"
    ]


def test_spaces_in_project_become_underscores(monkeypatch):
    body = json.dumps([req("REQ-1", "Login  Project")]).encode()
    with make_client(monkeypatch, FakeReviewer()) as client:
        data = submit(client, body).json()
        job = wait_for_job(client, data["job_id"])

    assert list(job["reviews"]) == ["REQ-1@Login_Project"]
    assert job["reviews"]["REQ-1@Login_Project"]["project"] == "Login_Project"


# --- .jsonl uploads --------------------------------------------------------------


def test_jsonl_upload_is_reviewed_and_blank_lines_are_ignored(monkeypatch):
    body = jsonl(req("REQ-1"), "", req("REQ-2", text="The system shall do thing 2."), "")
    with make_client(monkeypatch, FakeReviewer()) as client:
        resp = submit(client, body, filename="reqs.jsonl")
        job = wait_for_job(client, resp.json()["job_id"])

    assert resp.status_code == 202
    assert (resp.json()["total"], resp.json()["skipped_count"]) == (2, 0)
    assert list(job["reviews"]) == ["REQ-1@P", "REQ-2@P"]


def test_jsonl_bad_lines_are_skipped_with_the_physical_line_number(monkeypatch):
    body = jsonl(req("REQ-1"), ",,,", {"req_id": "REQ-3"}, req("REQ-4", text="The system shall do thing 4."))
    reviewer = FakeReviewer()
    with make_client(monkeypatch, reviewer) as client:
        resp = submit(client, body, filename="reqs.jsonl")
        job = wait_for_job(client, resp.json()["job_id"])

    data = resp.json()
    assert resp.status_code == 202
    assert (data["total"], data["skipped_count"]) == (2, 2)
    assert data["warnings"][0].startswith("line 2: not uploaded, invalid JSON")
    assert data["warnings"][1].startswith("line 3: not uploaded, project:")
    assert list(job["reviews"]) == ["REQ-1@P", "REQ-4@P"]


def test_jsonl_with_nothing_usable_is_rejected(monkeypatch):
    reviewer = FakeReviewer()
    with make_client(monkeypatch, reviewer) as client:
        resp = submit(client, jsonl(",,,", {}), filename="reqs.jsonl")

    assert resp.status_code == 422
    assert resp.json()["detail"]["invalid_items"] == 2
    assert reviewer.thread_ids == []


def test_jsonl_with_only_blank_lines_is_rejected(monkeypatch):
    with make_client(monkeypatch, FakeReviewer()) as client:
        resp = submit(client, b"\n\n", filename="reqs.jsonl")

    assert resp.status_code == 422
    assert resp.json()["detail"]["errors"] == ["file contains no requirements"]


def test_the_extension_chooses_the_parser(monkeypatch):
    with make_client(monkeypatch, FakeReviewer()) as client:
        # JSONL content in a .json file is one syntax error, not a list of lines.
        as_json = submit(client, jsonl(req("REQ-1"), req("REQ-2")), filename="reqs.json")
        # A JSON array in a .jsonl file is one line holding a list, not an object.
        as_jsonl = submit(client, requirements_file(2), filename="reqs.jsonl")

    assert as_json.status_code == 422
    assert as_json.json()["detail"]["errors"][0].startswith("line 2, column 1:")
    assert as_jsonl.status_code == 422
    assert as_jsonl.json()["detail"]["errors"][0].startswith("line 1: not uploaded")
