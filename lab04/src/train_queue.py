"""Kolejka pełnych runów — dwa workery: `train_queue.py --gpu 0` i `--gpu 1`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from config import RunConfig
from train import run_dir
from utils import MAX_BS_JSON, RESULTS_DIR, SRC, read_json, write_json

CLAIM_STALE_S = 6 * 3600

# Najdłuższe runy pierwsze (szacunek czasu).
RUN_ORDER = [
    "tf32-max",
    "gc-max",
    "bf16-max",
    "flash-max",
    "win256-max",
    "gc-b0",
    "bf16-b0",
    "flash-b0",
    "win256-b0",
    "win128-b0",
    "win512-b0",
]


def build_runs() -> dict[str, RunConfig]:
    mb = read_json(MAX_BS_JSON)
    b0 = int(mb["baseline_batch"])
    reg = mb["regimes"]

    def bs(key: str, use_max: bool) -> int:
        return int(reg[key] if use_max else b0)

    runs = [
        RunConfig("tf32-max", "tf32", "naive", None, False, bs("tf32", True), 0, True, True),
        RunConfig("bf16-b0", "bf16", "naive", None, False, b0, 0, True, False),
        RunConfig("bf16-max", "bf16", "naive", None, False, bs("bf16", True), 0, True, True),
        RunConfig("flash-b0", "bf16", "flash", None, False, b0, 0, True, False),
        RunConfig("flash-max", "bf16", "flash", None, False, bs("flash", True), 0, True, True),
        RunConfig("win256-b0", "bf16", "window", 256, False, b0, 0, True, False),
        RunConfig("win256-max", "bf16", "window", 256, False, bs("window256", True), 0, True, True),
        RunConfig("gc-b0", "bf16", "naive", None, True, b0, 0, True, False),
        RunConfig("gc-max", "bf16", "naive", None, True, bs("gc", True), 0, True, True),
        RunConfig("win128-b0", "bf16", "window", 128, False, b0, 0, True, False),
        RunConfig("win512-b0", "bf16", "window", 512, False, b0, 0, True, False),
    ]
    return {r.tag: r for r in runs}


def try_claim(tag: str, gpu: int) -> bool:
    out = run_dir(tag)
    out.mkdir(parents=True, exist_ok=True)
    result = out / "result.json"
    if result.is_file():
        return False
    claim = out / ".claimed"
    if claim.is_file():
        try:
            content = claim.read_text(encoding="utf-8").strip()
            pid_s, gpu_s = content.split(":", 1) if ":" in content else ("0", content)
            pid = int(pid_s)
            if gpu_s != str(gpu):
                return False
            try:
                os.kill(pid, 0)
                if time.time() - claim.stat().st_mtime < CLAIM_STALE_S:
                    return False
            except OSError:
                claim.unlink(missing_ok=True)
        except (ValueError, OSError):
            claim.unlink(missing_ok=True)
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()}:{gpu}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def release_claim(tag: str) -> None:
    (run_dir(tag) / ".claimed").unlink(missing_ok=True)


def launch_run(run: RunConfig, gpu: int) -> None:
    py = sys.executable
    train_py = SRC / "train.py"
    cmd = [
        py,
        str(train_py),
        "--tag",
        run.tag,
        "--precision",
        run.precision,
        "--attn",
        run.attn,
        "--batch-size",
        str(run.batch_size),
        "--gpu",
        str(gpu),
    ]
    if run.window_size is not None:
        cmd.extend(["--window", str(run.window_size)])
    if run.grad_checkpointing:
        cmd.append("--grad-checkpointing")
    env = os.environ.copy()
    subprocess.run(cmd, check=True, cwd=SRC.parent, env=env)


def worker(gpu: int) -> None:
    runs = build_runs()
    pending = [t for t in RUN_ORDER if t in runs and not (run_dir(t) / "result.json").is_file()]
    write_json(RESULTS_DIR / f"queue_gpu{gpu}.json", {"pending": pending, "worker_gpu": gpu})
    for tag in RUN_ORDER:
        if tag not in runs:
            continue
        if (run_dir(tag) / "result.json").is_file():
            continue
        if not try_claim(tag, gpu):
            continue
        run = runs[tag]
        print(f"[gpu{gpu}] start {tag} bs={run.batch_size}")
        try:
            launch_run(run, gpu)
        except subprocess.CalledProcessError:
            release_claim(tag)
            raise
        finally:
            release_claim(tag)
    print(f"[gpu{gpu}] kolejka pusta")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, required=True)
    args = p.parse_args()
    if not MAX_BS_JSON.is_file():
        raise SystemExit(f"Brak {MAX_BS_JSON}")
    worker(args.gpu)


if __name__ == "__main__":
    main()