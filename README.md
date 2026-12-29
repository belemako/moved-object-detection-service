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
.venv/bin/python benchmark.py --workers 1 3 --jobs 9
```

The script changes the number of running workers, so run it when no other jobs
are in progress. It waits for the workers to load the model, warms them up, and
then measures how long a batch of jobs takes from submission until every job is
complete.

Measured on this Mac with Docker limited to 8 CPUs and 4 GB of memory:

| Workers | Jobs | Time | Speedup |
| --- | --- | --- | --- |
| 1 | 9 | 19.07 s | 1.00x |
| 3 | 9 | 21.49 s | 0.89x |

Three workers were slightly slower than one. Each worker loads its own copy of
the model, and with only 4 GB available to Docker, the workers competed for
memory. More workers help when the machine has enough CPU and memory for each
of them. The raw results are in `benchmarks/results.json`.

## Tests

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest -q
```
