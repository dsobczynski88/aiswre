"""INCOSE requirement reviewer API.

Clients upload a .json file containing an array of requirements, or a .jsonl
file with one requirement object per line (`req_id`, `project`, `text`). The
format is chosen by the file extension. Each entry is validated up front: valid
ones start a background review job, invalid or duplicate ones are skipped and
reported as warnings. The upload is rejected (422) only when nothing usable
remains or a .json file cannot be parsed at all. The response carries the job
id, which the client polls for per-requirement results. Each requirement is
reviewed independently and concurrently, bounded by a single process-wide limit.

Parsing lives in `aiswre.uploads` and job running in `aiswre.jobs`; this module
only holds the HTTP endpoints.

Endpoints (all under /api/v1):
    GET  /health                    liveness check
    POST /requirements/review       upload a file, returns 202 {job_id, total, skipped_count, warnings}
    GET  /jobs/{job_id}             status and per-requirement results
    POST /jobs/{job_id}/cancel      stop a running job
"""

import os
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel

from aiswre.jobs import Job, JobManager, build_reviewer_node, set_reviewer_node
from aiswre.uploads import RequirementsFileError, parse_requirements

# Starlette buffers the whole upload before the handler runs; the real size
# limit must be enforced by the reverse proxy (e.g. nginx client_max_body_size).
MAX_BYTES = 5 * 1024 * 1024
MAX_CONCURRENT_REVIEWS = int(os.getenv("MAX_CONCURRENT_REVIEWS", "8"))


class SubmittedJob(BaseModel):
    job_id: str
    total: int
    skipped_count: int = 0
    warnings: list[str] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    set_reviewer_node(build_reviewer_node())
    app.state.jobs = JobManager(MAX_CONCURRENT_REVIEWS)
    yield
    await app.state.jobs.shutdown()

app = FastAPI(lifespan=lifespan)
router = APIRouter(prefix="/api/v1")


def _job_or_404(request: Request, job_id: str) -> Job:
    job = request.app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/requirements/review", status_code=202)
async def submit_review(
    request: Request,
    file: UploadFile = File(
        ..., description="A .json file (array of requirements) or a .jsonl file (one per line)"
    ),
) -> SubmittedJob:
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File too large")

    try:
        # utf-8-sig strips the BOM some Windows editors add, which json.loads rejects.
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 text")

    try:
        is_jsonl = (file.filename or "").lower().endswith(".jsonl")
        upload = parse_requirements(content, jsonl=is_jsonl)
    except RequirementsFileError as e:
        raise HTTPException(
            status_code=422,
            detail={"invalid_items": e.total, "errors": e.errors},
        )

    job = request.app.state.jobs.submit(upload)
    return SubmittedJob(
        job_id=job.job_id,
        total=job.total,
        skipped_count=job.skipped_count,
        warnings=job.warnings,
    )


@router.get("/jobs/{job_id}")
async def get_job(request: Request, job_id: str) -> Job:
    return _job_or_404(request, job_id)


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(request: Request, job_id: str) -> Job:
    job = _job_or_404(request, job_id)
    if not request.app.state.jobs.cancel(job_id):
        raise HTTPException(status_code=409, detail=f"Job is already {job.status}")
    return job


# include_router copies the routes registered so far, so it must come last.
app.include_router(router)
