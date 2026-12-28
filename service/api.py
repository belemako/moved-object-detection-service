import io
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

STORAGE_DIR = Path("storage")

app = FastAPI(title="Moved Object Detection")


def read_photo(upload: UploadFile, name: str) -> bytes:
    data = upload.file.read()
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
    except (OSError, ValueError):
        raise HTTPException(status_code=400, detail=f"The {name} photo is not a valid image.")
    return data


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/jobs", status_code=202)
def create_job(before: UploadFile = File(...), after: UploadFile = File(...)):
    before_data = read_photo(before, "before")
    after_data = read_photo(after, "after")

    job_id = str(uuid4())
    directory = STORAGE_DIR / job_id
    directory.mkdir(parents=True)
    (directory / "before").write_bytes(before_data)
    (directory / "after").write_bytes(after_data)

    return {"job_id": job_id, "status": "queued"}
