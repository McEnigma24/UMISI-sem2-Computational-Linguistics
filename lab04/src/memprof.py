"""Profil pamięci: fazy kroku, PyTorch Profiler timeline, snapshot CUDA."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.amp import autocast
from torch.profiler import ProfilerActivity, profile, record_function

from config import REGIME_SPECS, RunConfig
from data import blocks_to_batch, load_memmap
from run_step import setup_run
from utils import MAX_BS_JSON, RESULTS_DIR, cuda_sync, empty_cuda_cache, read_json, write_json


def _static_mib(device: torch.device) -> float:
    return torch.cuda.memory_allocated(device) / 2**20


def _one_step_peak(run: RunConfig, step: int = 5) -> dict[str, float]:
    device, model, opt, sampler, train_cfg = setup_run(run)
    bs = run.model_config().block_size
    train_data = load_memmap("train")
    model.train()
    bids = sampler.batch_block_ids(step % sampler.steps)
    x, y = blocks_to_batch(train_data, bids, bs, device)

    static = _static_mib(device)
    torch.cuda.reset_peak_memory_stats(device)

    opt.zero_grad(set_to_none=True)
    use_amp = run.precision == "bf16"
    with autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        _, loss = model(x, y)
    cuda_sync()
    fwd_peak = torch.cuda.max_memory_allocated(device) / 2**20

    torch.cuda.reset_peak_memory_stats(device)
    hold = torch.cuda.memory_allocated(device) / 2**20
    loss.backward()
    cuda_sync()
    bwd_peak = torch.cuda.max_memory_allocated(device) / 2**20

    torch.cuda.reset_peak_memory_stats(device)
    torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
    opt.step()
    cuda_sync()
    full_peak = torch.cuda.max_memory_allocated(device) / 2**20

    del model, opt, x, y, loss
    empty_cuda_cache()
    return {
        "static_mib": round(static, 2),
        "forward_peak_mib": round(fwd_peak, 2),
        "activations_after_fwd_mib": round(hold, 2),
        "backward_peak_mib": round(bwd_peak, 2),
        "step_peak_mib": round(full_peak, 2),
        "forward_delta_mib": round(fwd_peak - static, 2),
        "backward_delta_mib": round(bwd_peak - static, 2),
        "step_delta_mib": round(full_peak - static, 2),
    }


def _profiler_timeline(run: RunConfig, out_json: Path) -> None:
    device, model, opt, sampler, train_cfg = setup_run(run)
    bs = run.model_config().block_size
    train_data = load_memmap("train")
    model.train()
    bids = sampler.batch_block_ids(0)
    x, y = blocks_to_batch(train_data, bids, bs, device)
    use_amp = run.precision == "bf16"

    def _step() -> None:
        opt.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        opt.step()

    with profile(
        activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU],
        profile_memory=True,
        record_shapes=True,
        with_stack=True,
    ) as prof:
        with record_function("train_step"):
            _step()
    prof.export_memory_timeline(str(out_json))
    table_path = out_json.with_suffix(".txt")
    top = prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=20)
    table_path.write_text(top, encoding="utf-8")
    del model, opt, x, y
    empty_cuda_cache()


def _memory_snapshot(run: RunConfig, out_pickle: Path) -> None:
    device, model, opt, sampler, train_cfg = setup_run(run)
    bs = run.model_config().block_size
    train_data = load_memmap("train")
    model.train()
    bids = sampler.batch_block_ids(0)
    x, y = blocks_to_batch(train_data, bids, bs, device)
    use_amp = run.precision == "bf16"
    try:
        torch.cuda.memory._record_memory_history(max_entries=100_000)
        opt.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(x, y)
        loss.backward()
        torch.cuda.memory._dump_snapshot(str(out_pickle))
    finally:
        try:
            torch.cuda.memory._record_memory_history(enabled=None)
        except Exception:
            pass
    del model, opt, x, y, loss
    empty_cuda_cache()


def profile_all(b0: int, gpu: int = 0) -> None:
    out_dir = RESULTS_DIR / "memprof"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    timeline_keys = ("tf32", "bf16", "flash", "gc")
    for spec in REGIME_SPECS:
        if spec["key"] == "gc_flash":
            continue
        run = RunConfig(
            tag=f"prof-{spec['key']}",
            precision=spec["precision"],
            attn=spec["attn"],
            window_size=spec["window_size"],
            grad_checkpointing=spec["grad_checkpointing"],
            batch_size=b0,
            gpu=gpu,
            needs_free_gpu=True,
        )
        print(f"[memprof] {spec['key']} batch={b0}")
        rows[spec["key"]] = _one_step_peak(run)
        if spec["key"] in timeline_keys:
            _profiler_timeline(run, out_dir / f"timeline_{spec['key']}.json")
            _memory_snapshot(run, out_dir / f"snapshot_{spec['key']}.pickle")

    write_json(out_dir / "phase_peaks.json", {"baseline_batch": b0, "regimes": rows, "gpu": gpu})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    if not MAX_BS_JSON.is_file():
        raise SystemExit(f"Brak {MAX_BS_JSON}")
    b0 = int(read_json(MAX_BS_JSON)["baseline_batch"])
    profile_all(b0, gpu=args.gpu)


if __name__ == "__main__":
    main()