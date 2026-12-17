"""Review jobs: run each requirement in the background and track progress."""

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, computed_field

from aiswre.agents.clients import RateLimitOpenAIClient
from aiswre.agents.requirement_reviewer.nodes import make_reviewer_node
from aiswre.agents.shared.core import Requirement
from aiswre.core.cache import ReviewCacheManager
from aiswre.core.config import settings
from aiswre.uploads import ParsedUpload

logger = logging.getLogger(__name__)

_reviewer_node = None


def build_reviewer_node():
    """One reviewer for this process, writing cache files under ``CACHE_DIR``."""
    cache = ReviewCacheManager(settings.resolve_path(settings.cache_dir))
    return make_reviewer_node(
        RateLimitOpenAIClient.from_settings(settings),
        settings.openai_model,
        settings.resolve_model_kwargs(),
        settings.prompt_config,
        cache_manager=cache,
    )


def set_reviewer_node(node) -> None:
    """Install the node ``review_requirement`` calls. ``None`` clears it."""
    global _reviewer_node
    _reviewer_node = node


def _reviewer():
    global _reviewer_node
    if _reviewer_node is None:
        _reviewer_node = build_reviewer_node()
    return _reviewer_node


async def review_requirement(requirement: Requirement, *, thread_id: str) -> dict[str, Any]:
    """Review one requirement and return its findings.

    The reviewer runs with cache mode ``on``, so a repeated requirement reuses
    the newest stored review. ``thread_id`` is accepted for a future checkpointer
    and is not used. Must stay async: a blocking call here would stall every job
    on the event loop.
    """
    del thread_id
    state = await _reviewer()(
        {"requirement": requirement, "cache_mode": "on", "enable_split": True}
    )
    review = state.get("review") if isinstance(state, dict) else None
    return review.model_dump() if review is not None else {}


class RequirementReview(BaseModel):
    key: str
    req_id: str
    project: str
    status: Literal["pending", "completed", "failed"] = "pending"
    findings: dict[str, Any] | None = None
    error: str | None = None

    @classmethod
    def of(cls, req: Requirement, **fields: Any) -> "RequirementReview":
        return cls(key=req.key, req_id=req.req_id, project=req.project, **fields)


class Job(BaseModel):
    job_id: str
    status: Literal["running", "completed", "failed", "cancelled"] = "running"
    created_at: datetime
    finished_at: datetime | None = None
    reviews: dict[str, RequirementReview]
    # Entries from the upload that were skipped (invalid or duplicate).
    skipped_count: int = 0
    warnings: list[str] = []

    @computed_field
    @property
    def total(self) -> int:
        return len(self.reviews)

    @computed_field
    @property
    def completed(self) -> int:
        return sum(r.status == "completed" for r in self.reviews.values())

    @computed_field
    @property
    def failed(self) -> int:
        return sum(r.status == "failed" for r in self.reviews.values())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobManager:
    """Runs review jobs as background tasks and tracks their progress.

    Job state lives in this process: it is lost on restart (including
    uvicorn --reload) and is not shared across workers. Run a single worker,
    or move jobs to Redis/a database before scaling out.
    """

    def __init__(self, max_concurrent_reviews: int):
        self._jobs: dict[str, Job] = {}
        # asyncio keeps only weak references to tasks; holding them here stops
        # a running job from being garbage-collected mid-review.
        self._tasks: dict[str, asyncio.Task] = {}
        # Shared by all jobs, so total concurrent LLM work stays bounded no
        # matter how many jobs are submitted.
        self._semaphore = asyncio.Semaphore(max_concurrent_reviews)

    def submit(self, upload: ParsedUpload) -> Job:
        requirements = upload.requirements
        job = Job(
            job_id=uuid.uuid4().hex,
            created_at=_now(),
            reviews={r.key: RequirementReview.of(r) for r in requirements},
            skipped_count=upload.skipped_count,
            warnings=upload.warnings,
        )
        self._jobs[job.job_id] = job
        task = asyncio.create_task(self._run(job, requirements))
        self._tasks[job.job_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(job.job_id, None))
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        task = self._tasks.get(job_id)
        if task is None:
            return False
        task.cancel()
        return True

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(self, job: Job, requirements: list[Requirement]) -> None:
        async def review_one(index: int, req: Requirement) -> None:
            async with self._semaphore:
                try:
                    findings = await review_requirement(
                        req, thread_id=f"{job.job_id}-{index:04d}"
                    )
                except Exception:
                    # One failed review must not abort the rest of the job. The
                    # traceback stays in the server log; exception text can carry
                    # provider details, so the client only gets the job id.
                    logger.exception("Review of %s failed in job %s", req.key, job.job_id)
                    job.reviews[req.key] = RequirementReview.of(
                        req,
                        status="failed",
                        error=f"Internal error. Quote job_id {job.job_id}.",
                    )
                else:
                    job.reviews[req.key] = RequirementReview.of(
                        req, status="completed", findings=findings
                    )

        try:
            await asyncio.gather(*(review_one(i, r) for i, r in enumerate(requirements)))
        except asyncio.CancelledError:
            job.status = "cancelled"
            job.finished_at = _now()
            raise
        job.status = "failed" if job.failed == job.total else "completed"
        job.finished_at = _now()
