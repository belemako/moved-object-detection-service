import os
from pathlib import Path

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/moved_objects"
)
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "storage"))
