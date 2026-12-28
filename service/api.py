import io
import json
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

import redis
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from detect_changes import align_to_after
from service.config import (
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    QUEUE_NAME,
    REDIS_URL,
    STORAGE_DIR,
)
from service.db import Job, SessionLocal, init_db

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Moved Object Detection", lifespan=lifespan)
queue = redis.Redis.from_url(REDIS_URL, decode_responses=True)


def read_photo(upload: UploadFile, name: str) -> tuple[bytes, tuple[int, int]]:
    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail=f"The {name} photo is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The {name} photo is larger than {MAX_UPLOAD_BYTES} bytes.",
        )

    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in SUPPORTED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail=f"The {name} photo must be a JPEG, PNG, or WebP image.",
                )
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail=f"The {name} photo has more than {MAX_IMAGE_PIXELS} pixels.",
                )
            if min(image.size) < 16:
                raise HTTPException(
                    status_code=400,
                    detail=f"The {name} photo must be at least 16 by 16 pixels.",
                )
            image.load()
            return data, image.size
    except (OSError, ValueError):
        raise HTTPException(status_code=400, detail=f"The {name} photo is not a valid image.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/jobs", status_code=202)
def create_job(before: UploadFile = File(...), after: UploadFile = File(...)):
    before_data, before_size = read_photo(before, "before")
    after_data, after_size = read_photo(after, "after")
    try:
        align_to_after([], before_size, after_size)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    job_id = str(uuid4())
    directory = STORAGE_DIR / job_id
    directory.mkdir(parents=True)
    (directory / "before").write_bytes(before_data)
    (directory / "after").write_bytes(after_data)

    with SessionLocal.begin() as session:
        session.add(Job(id=job_id, status="queued"))

    try:
        queue.lpush(QUEUE_NAME, job_id)
    except redis.RedisError:
        with SessionLocal.begin() as session:
            session.get(Job, job_id).status = "failed"
        raise HTTPException(status_code=503, detail="Could not add the job to the queue.")

    return {"job_id": job_id, "status": "queued"}


def find_job(job_id: UUID) -> Job:
    with SessionLocal() as session:
        job = session.get(Job, str(job_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/jobs/{job_id}")
def get_job(job_id: UUID):
    job = find_job(job_id)
    response = {
        "job_id": job.id,
        "status": job.status,
        "attempts": job.attempts,
        "error": job.error,
        "created_at": job.created_at,
    }
    if job.status == "completed":
        report = STORAGE_DIR / job.id / "changes.json"
        response["result"] = json.loads(report.read_text())
        response["image_url"] = f"/jobs/{job.id}/image"
    return response


@app.get("/jobs/{job_id}/image")
def get_job_image(job_id: UUID):
    job = find_job(job_id)
    if job.status != "completed":
        raise HTTPException(status_code=409, detail=f"Job is {job.status}.")
    return FileResponse(STORAGE_DIR / job.id / "annotated.png", media_type="image/png")
