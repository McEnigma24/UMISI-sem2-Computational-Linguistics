"""Wyszukiwanie największego batcha pod limitem 10.5 GiB + sonda peaks."""

from __future__ import annotations

import argparse
import gc

import torch

from config import REGIME_SPECS, RunConfig
from data import blocks_to_batch, load_memmap
from run_step import forward_backward, lr_at_step, setup_run
from utils import MAX_BS_JSON, MEM_BUDGET_GIB, RESULTS_DIR, cuda_sync, empty_cuda_cache, write_json


def _probe_peak(spec: dict, batch_size: int, gpu: int) -> float | None:
    run = RunConfig(
        tag="probe",
        precision=spec["precision"],
        attn=spec["attn"],
        window_size=spec["window_size"],
        grad_checkpointing=spec["grad_checkpointing"],
        batch_size=batch_size,
        gpu=gpu,
        needs_free_gpu=True,
    )
    try:
        device, model, opt, sampler, train_cfg = setup_run(run)
        train_data = load_memmap("train")
        bs = run.model_config().block_size
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        for s in range(20):
            lr = lr_at_step(s, sampler.steps, train_cfg)
            for pg in opt.param_groups:
                pg["lr"] = lr
            bids = sampler.batch_block_ids(s % max(1, sampler.steps))
            x, y = blocks_to_batch(train_data, bids, bs, device)
            forward_backward(model, opt, x, y, run.precision, train_cfg.grad_clip)
        cuda_sync()
        return torch.cuda.max_memory_allocated(device) / 2**20
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        gc.collect()
        empty_cuda_cache()


def _try_batch(spec: dict, batch_size: int, gpu: int, steps: int = 20) -> bool:
    return _probe_peak(spec, batch_size, gpu) is not None


def search_max(spec: dict, gpu: int, hi_start: int = 32) -> tuple[int, dict[int, float]]:
    probes: dict[int, float] = {}
    p1 = _probe_peak(spec, 1, gpu)
    if p1 is None:
        return 0, {}
    probes[1] = round(p1, 2)
    lo, hi = 1, hi_start
    while True:
        peak = _probe_peak(spec, hi, gpu)
        if peak is None:
            break
        probes[hi] = round(peak, 2)
        lo = hi
        hi *= 2
        if hi > 128:
            break
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        peak = _probe_peak(spec, mid, gpu)
        if peak is None:
            hi = mid
        else:
            probes[mid] = round(peak, 2)
            lo = mid
    return lo, probes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    regimes: dict[str, int] = {}
    all_probes: dict[str, dict[str, float]] = {}
    for spec in REGIME_SPECS:
        key = spec["key"]
        print(f"[max_bs] {key} …")
        mx, probes = search_max(spec, args.gpu)
        regimes[key] = mx
        all_probes[key] = {str(k): v for k, v in sorted(probes.items())}
        print(f"[max_bs] {key} = {mx}")
    baseline = regimes["tf32"]
    payload = {
        "baseline_batch": baseline,
        "regimes": regimes,
        "probes_mib": all_probes,
        "gpu": args.gpu,
        "mem_budget_gib": MEM_BUDGET_GIB,
    }
    write_json(MAX_BS_JSON, payload)
    print(f"zapisano {MAX_BS_JSON}")


if __name__ == "__main__":
    main()