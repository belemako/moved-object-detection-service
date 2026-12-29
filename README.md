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

## Benchmark

```bash
.venv/bin/python benchmark.py --workers 1 2 3 --jobs 24
```

The script changes the number of running workers, so run it when no other jobs
are in progress. It waits for the workers to load the model, warms them up, and
then measures how long a batch of jobs takes from submission until every job is
complete.

Each worker is limited to 2 PyTorch threads with `TORCH_NUM_THREADS=2`.
Measured on this Mac with Docker limited to 8 CPUs and 4 GB of memory:

| Workers | Jobs | Time | Speedup |
| --- | --- | --- | --- |
| 1 | 24 | 58.89 s | 1.00x |
| 2 | 24 | 47.69 s | 1.23x |
| 3 | 24 | 42.40 s | 1.39x |

Three workers finished the batch **1.39x** faster than one worker. The speedup
is smaller than the number of workers because they share the same CPUs and
memory. A later run with 36 jobs still found 3 workers to be the best setting,
at 1.21x. The latest raw results are in `benchmarks/results.json`.

## Tests

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest -q
```
