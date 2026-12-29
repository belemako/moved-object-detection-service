import json
import time
import os 
import torch

import redis

from detect_changes import Detector, analyze_pair, load_image
from service.config import QUEUE_NAME, REDIS_URL, STORAGE_DIR
from service.db import Job, SessionLocal, init_db

MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 2


def update_job(job_id: str, **values) -> None:
    with SessionLocal.begin() as session:
        job = session.get(Job, job_id)
        for name, value in values.items():
            setattr(job, name, value)


def process_job(job_id: str, detector: Detector, queue: redis.Redis) -> None:
    with SessionLocal() as session:
        job = session.get(Job, job_id)
    if job is None or job.status != "queued":
        print(f"Skipping job {job_id}")
        return

    attempt = job.attempts + 1
    update_job(job_id, status="processing", attempts=attempt, error=None)
    directory = STORAGE_DIR / job_id
    try:
        before = load_image(directory / "before")
        after = load_image(directory / "after")
        result, image = analyze_pair(detector, before, after)
        image.save(directory / "annotated.png")
        (directory / "changes.json").write_text(json.dumps(result, indent=2) + "\n")
    except Exception as error:
        if attempt < MAX_ATTEMPTS:
            print(f"Job {job_id} failed on attempt {attempt}, retrying: {error}")
            time.sleep(RETRY_DELAY_SECONDS * attempt)
            update_job(job_id, status="queued", error=str(error))
            queue.lpush(QUEUE_NAME, job_id)
        else:
            update_job(job_id, status="failed", error=str(error))
            print(f"Job {job_id} failed after {attempt} attempts: {error}")
        return

    update_job(job_id, status="completed")
    print(f"Job {job_id} completed")


def main() -> None:
    threads = os.getenv("TORCH_NUM_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
    init_db()
    queue = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=None)
    print("Loading model...")
    detector = Detector()
    print("Worker ready")

    while True:
        _, job_id = queue.brpop(QUEUE_NAME)
        process_job(job_id, detector, queue)


if __name__ == "__main__":
    main()
