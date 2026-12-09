"""Jeden pełny epoch treningu LM + metryki czasu i pamięci."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from config import RunConfig, TrainConfig
from data import blocks_to_batch, load_memmap, warmup_steps
from evaluate import eval_split
from model import build_model, count_parameters
from run_step import forward_backward, lr_at_step, load_init_state, setup_run
from utils import (
    MEM_BUDGET_GIB,
    RESULTS_DIR,
    cuda_sync,
    read_json,
    timer,
    write_json,
)

CKPT_EVERY = 1000
RESUME_NAME = "resume.pt"


def run_dir(tag: str) -> Path:
    return RESULTS_DIR / tag


def _save_resume(
    path: Path,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    step: int,
    sampler_perm: torch.Tensor,
    wall_accum: float,
    train_cfg: TrainConfig,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "sampler_perm": sampler_perm,
            "wall_accum": wall_accum,
            "rng": {
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "train_cfg": train_cfg.__dict__,
        },
        path,
    )


def _try_load_resume(
    path: Path,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sampler,
) -> tuple[int, float, bool]:
    if not path.is_file():
        return 0, 0.0, False
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    sampler.perm = ckpt["sampler_perm"]
    torch.set_rng_state(ckpt["rng"]["cpu"])
    if ckpt["rng"].get("cuda") is not None:
        torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
    return int(ckpt["step"]) + 1, float(ckpt.get("wall_accum", 0.0)), True


def train_run(run: RunConfig) -> dict:
    out = run_dir(run.tag)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    if result_path.is_file() and not run.smoke:
        print(f"[skip] {run.tag} — result.json istnieje")
        return read_json(result_path)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    device, model, opt, sampler, train_cfg = setup_run(run)
    n_params = count_parameters(model)
    train_data = load_memmap("train")
    bs = run.model_config().block_size
    total_steps = run.max_steps if run.max_steps is not None else sampler.steps
    warmup = warmup_steps(total_steps, train_cfg)
    min_lr = train_cfg.lr * train_cfg.min_lr_ratio

    resume_path = out / RESUME_NAME
    start_step, wall_accum, resumed = _try_load_resume(resume_path, model, opt, sampler)

    log_csv = out / "train.csv"
    csv_mode = "a" if resumed and log_csv.is_file() else "w"
    writer = SummaryWriter(log_dir=str(out / "tb"))
    step_times: list[float] = []
    losses: list[float] = []
    timing_segment_start = start_step

    torch.cuda.reset_peak_memory_stats(device)
    t_epoch = timer()
    model.train()

    with log_csv.open(csv_mode, newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        if csv_mode == "w":
            w.writerow(["step", "loss", "lr", "step_ms", "tokens"])
        for step in range(start_step, total_steps):
            t0 = timer()
            lr = lr_at_step(step, total_steps, train_cfg)
            for pg in opt.param_groups:
                pg["lr"] = lr
            bids = sampler.batch_block_ids(step % sampler.steps)
            x, y = blocks_to_batch(train_data, bids, bs, device)
            loss = forward_backward(model, opt, x, y, run.precision, train_cfg.grad_clip)
            cuda_sync()
            dt_ms = (timer() - t0) * 1000
            tokens = (step + 1) * run.batch_size * bs
            if step >= timing_segment_start + 10:
                step_times.append(dt_ms)
            losses.append(loss)
            if step % train_cfg.log_interval == 0:
                w.writerow([step, loss, lr, round(dt_ms, 3), tokens])
                fcsv.flush()
                writer.add_scalar("train/loss", loss, step)
                writer.add_scalar("train/lr", lr, step)
            if (step + 1) % CKPT_EVERY == 0 and not run.smoke:
                seg_wall = timer() - t_epoch
                _save_resume(
                    resume_path,
                    model,
                    opt,
                    step,
                    sampler.perm,
                    wall_accum + seg_wall,
                    train_cfg,
                )
            if run.smoke and step >= 199:
                break

    wall = wall_accum + (timer() - t_epoch)
    peak_mib = torch.cuda.max_memory_allocated(device) / 2**20
    budget_ok = peak_mib <= MEM_BUDGET_GIB * 1024 * 1.02
    writer.close()

    timing_slice = step_times[10:30] if len(step_times) > 30 else step_times
    mean_step_ms = sum(timing_slice) / max(1, len(timing_slice))
    tokens = (step + 1) * run.batch_size * bs

    ckpt_path = out / "last.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_cfg": run.model_config().__dict__,
            "run": run.to_dict(),
        },
        ckpt_path,
    )

    metrics = {
        **run.to_dict(),
        "model_cfg": run.model_config().__dict__,
        "n_params": n_params,
        "total_steps": step + 1,
        "warmup_steps": warmup,
        "min_lr": min_lr,
        "resumed": resumed,
        "epoch_wall_seconds": wall,
        "mean_step_ms_steps_11_30": mean_step_ms,
        "tokens_trained": tokens,
        "tokens_per_second": tokens / wall if wall > 0 else 0,
        "peak_gpu_mem_mib": round(peak_mib, 2),
        "mem_budget_gib": MEM_BUDGET_GIB,
        "budget_ok": budget_ok,
        "final_loss": losses[-1] if losses else None,
    }

    eval_metrics = eval_split(ckpt_path, splits=("validation", "test"))
    metrics["eval"] = eval_metrics
    write_json(result_path, metrics)
    resume_path.unlink(missing_ok=True)
    print(f"[done] {run.tag} wall={wall:.1f}s step_ms={mean_step_ms:.2f} val_ppl={eval_metrics['validation']['perplexity']:.2f}")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--precision", default="tf32")
    p.add_argument("--attn", default="naive")
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    args = p.parse_args()
    run = RunConfig(
        tag=args.tag,
        precision=args.precision,  # type: ignore[arg-type]
        attn=args.attn,  # type: ignore[arg-type]
        window_size=args.window,
        grad_checkpointing=args.grad_checkpointing,
        batch_size=args.batch_size,
        gpu=args.gpu,
        smoke=args.smoke,
        max_steps=args.max_steps,
    )
    train_run(run)


if __name__ == "__main__":
    main()