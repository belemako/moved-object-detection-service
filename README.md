# Moved object detection

Compare two photos taken by the same fixed camera to find objects that moved,
appeared, or disappeared. Detection uses `facebook/detr-resnet-50`.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Usage

```bash
.venv/bin/python detect_changes.py samples/cats_before.jpg samples/cats_after.jpg --output-dir outputs/cats
```

The command writes `annotated.png` and `changes.json` to the output directory.

- `--confidence`: Minimum detection confidence, default `0.7`.
- `--movement-threshold`: Movement threshold as a fraction of the image diagonal,
  default `0.05` (5%).
- `--device`: `cpu` (default), `cuda`, or `mps`.
- `--output-dir`: Folder for the results, default `outputs`.

Objects are matched only when they have the same label. The matcher first pairs
objects that stayed in place, then pairs the remaining objects using distance
and color.

## Run the service locally

Start PostgreSQL and Redis, then run the API and a worker in separate terminals:

```bash
brew services start postgresql@16 redis
DATABASE_URL=postgresql+psycopg://localhost/moved_objects .venv/bin/uvicorn service.api:app --reload
DATABASE_URL=postgresql+psycopg://localhost/moved_objects .venv/bin/python -m service.worker
```

Open http://127.0.0.1:8000/docs to upload photos and check job results.

## Run with Docker Compose

```bash
docker compose up --build -d
docker compose up -d --scale worker=3
docker compose down
```

The first build takes a while because it downloads PyTorch and the model.
API and workers share a volume for photos and results.

## Tests

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest -q
```
