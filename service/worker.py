import json

import redis

from detect_changes import Detector, analyze_pair, load_image
from service.config import QUEUE_NAME, REDIS_URL, STORAGE_DIR
from service.db import Job, SessionLocal, init_db


def set_status(job_id: str, status: str) -> None:
    with SessionLocal.begin() as session:
        session.get(Job, job_id).status = status


def process_job(job_id: str, detector: Detector) -> None:
    with SessionLocal() as session:
        job = session.get(Job, job_id)
    if job is None or job.status != "queued":
        print(f"Skipping job {job_id}")
        return

    set_status(job_id, "processing")
    directory = STORAGE_DIR / job_id
    try:
        before = load_image(directory / "before")
        after = load_image(directory / "after")
        result, image = analyze_pair(detector, before, after)
        image.save(directory / "annotated.png")
        (directory / "changes.json").write_text(json.dumps(result, indent=2) + "\n")
    except Exception as error:
        set_status(job_id, "failed")
        print(f"Job {job_id} failed: {error}")
        return

    set_status(job_id, "completed")
    print(f"Job {job_id} completed")


def main() -> None:
    init_db()
    queue = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=None)
    print("Loading model...")
    detector = Detector()
    print("Worker ready")

    while True:
        _, job_id = queue.brpop(QUEUE_NAME)
        process_job(job_id, detector)


if __name__ == "__main__":
    main()
