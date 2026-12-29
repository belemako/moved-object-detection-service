"""Measure how long a batch of jobs takes with different numbers of workers."""

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
SAMPLES = ["cats", "street", "winter"]


def docker_compose(*args: str) -> None:
    subprocess.run(["docker", "compose", *args], cwd=ROOT, check=True)


def wait_for_workers(count: int) -> None:
    """Wait until the requested number of workers has loaded the model."""
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        ids = subprocess.check_output(
            ["docker", "compose", "ps", "-q", "worker"], cwd=ROOT, text=True
        ).split()
        ready = 0
        for container in ids:
            logs = subprocess.run(
                ["docker", "logs", container],
                capture_output=True,
                text=True,
            )
            if "Worker ready" in logs.stdout + logs.stderr:
                ready += 1
        if len(ids) == count and ready == count:
            return
        time.sleep(2)
    raise TimeoutError("Workers did not become ready.")


def submit(client: httpx.Client, sample: str) -> str:
    with (
        open(ROOT / "samples" / f"{sample}_before.jpg", "rb") as before,
        open(ROOT / "samples" / f"{sample}_after.jpg", "rb") as after,
    ):
        response = client.post("/jobs", files={"before": before, "after": after})
    response.raise_for_status()
    return response.json()["job_id"]


def wait_for_jobs(client: httpx.Client, job_ids: list[str]) -> None:
    pending = set(job_ids)
    deadline = time.monotonic() + 600
    while pending:
        if time.monotonic() > deadline:
            raise TimeoutError("Jobs did not finish in time.")
        for job_id in list(pending):
            status = client.get(f"/jobs/{job_id}").json()["status"]
            if status == "failed":
                raise RuntimeError(f"Job {job_id} failed.")
            if status == "completed":
                pending.remove(job_id)
        if pending:
            time.sleep(0.2)


def run_batch(client: httpx.Client, jobs: int) -> float:
    start = time.perf_counter()
    job_ids = [submit(client, SAMPLES[i % len(SAMPLES)]) for i in range(jobs)]
    wait_for_jobs(client, job_ids)
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--jobs", type=int, default=9)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "results.json")
    args = parser.parse_args()

    results = []
    with httpx.Client(base_url=args.url, timeout=30) as client:
        client.get("/health").raise_for_status()
        for count in args.workers:
            print(f"Starting {count} worker(s)...")
            docker_compose("up", "-d", "--no-recreate", "--scale", f"worker={count}", "worker")
            wait_for_workers(count)

            # Warm up each worker so model startup is not included.
            wait_for_jobs(client, [submit(client, "cats") for _ in range(count)])

            seconds = run_batch(client, args.jobs)
            results.append({"workers": count, "jobs": args.jobs, "seconds": round(seconds, 2)})
            print(f"{count} worker(s): {args.jobs} jobs in {seconds:.2f} seconds")

    docker_compose("up", "-d", "--no-recreate", "--scale", "worker=1", "worker")

    baseline = results[0]["seconds"]
    for result in results:
        result["speedup"] = round(baseline / result["seconds"], 2)

    report = {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "results": results,
    }
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    print("\nWorkers | Jobs | Seconds | Speedup")
    for r in results:
        print(f"{r['workers']:7d} | {r['jobs']:4d} | {r['seconds']:7.2f} | {r['speedup']:6.2f}x")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
