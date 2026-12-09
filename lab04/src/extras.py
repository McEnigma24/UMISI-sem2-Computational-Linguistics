"""Dodatkowe pomiary: czysty FP32, GC+Flash max BS, mikro-benchmark attention, hardware."""

from __future__ import annotations

import platform
import subprocess
import time

import torch

from config import RunConfig
from data import blocks_to_batch, load_memmap
from find_max_bs import search_max
from run_step import forward_backward, setup_run
from utils import MAX_BS_JSON, MEM_BUDGET_GIB, RESULTS_DIR, cuda_sync, read_json, write_json


def collect_hardware() -> dict:
    info: dict = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mem_budget_gib": MEM_BUDGET_GIB,
    }
    try:
        import flash_attn

        info["flash_attn"] = flash_attn.__version__
    except Exception:
        info["flash_attn"] = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        )
        info["gpus"] = [line.strip() for line in out.strip().splitlines()]
    except Exception:
        info["gpus"] = []
    return info


def fp32_no_tf32(gpu: int = 0, steps: int = 20, batch: int = 4) -> dict:
    run = RunConfig("extra-fp32-notf32", precision="fp32", batch_size=batch, gpu=gpu, max_steps=steps)
    device, model, opt, sampler, train_cfg = setup_run(run)
    train_data = load_memmap("train")
    bs = run.model_config().block_size
    times = []
    for step in range(steps):
        t0 = time.perf_counter()
        bids = sampler.batch_block_ids(step % sampler.steps)
        x, y = blocks_to_batch(train_data, bids, bs, device)
        forward_backward(model, opt, x, y, "fp32", train_cfg.grad_clip)
        cuda_sync()
        times.append((time.perf_counter() - t0) * 1000)
    return {"mean_step_ms": sum(times) / len(times), "batch": batch, "steps": steps}


def gc_flash_max(gpu: int = 0) -> dict:
    spec = {"key": "gc_flash", "precision": "bf16", "attn": "flash", "window_size": None, "grad_checkpointing": True}
    mx, probes = search_max(spec, gpu)
    return {"max_batch": mx, "probes_mib": {str(k): v for k, v in probes.items()}}


def attention_micro() -> None:
    from flash_attn import flash_attn_func

    rows = []
    for seq in (512, 1024, 2048, 4096, 8192):
        b, h, d = 4, 8, 64
        q, k, v = (
            torch.randn(b, seq, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for _ in range(3)
        )

        def bench_naive():
            qt = q.transpose(1, 2)
            kt = k.transpose(1, 2)
            vt = v.transpose(1, 2)
            att = (qt @ kt.transpose(-2, -1)) / d**0.5
            m = torch.tril(torch.ones(seq, seq, device="cuda", dtype=torch.bool))
            (att.masked_fill(~m, float("-inf")).softmax(-1) @ vt).sum().backward()

        def bench_flash():
            flash_attn_func(q, k, v, causal=True).sum().backward()

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            bench_naive()
            torch.cuda.synchronize()
            naive_ms = (time.perf_counter() - t0) * 1000
            naive_mib = torch.cuda.max_memory_allocated() / 2**20
        except torch.cuda.OutOfMemoryError:
            naive_ms, naive_mib = None, None
        torch.cuda.empty_cache()
        q.grad = k.grad = v.grad = None
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        bench_flash()
        torch.cuda.synchronize()
        flash_ms = (time.perf_counter() - t0) * 1000
        flash_mib = torch.cuda.max_memory_allocated() / 2**20
        rows.append(
            {"seq": seq, "naive_ms": naive_ms, "naive_mib": naive_mib, "flash_ms": flash_ms, "flash_mib": flash_mib}
        )
    write_json(RESULTS_DIR / "attention_micro.json", {"rows": rows})
    print("zapisano attention_micro.json")


def main() -> None:
    write_json(RESULTS_DIR / "hardware.json", collect_hardware())
    out = RESULTS_DIR / "extras.json"
    payload: dict = {}
    if MAX_BS_JSON.is_file():
        mb = read_json(MAX_BS_JSON)
        payload["gc_flash_max_batch"] = gc_flash_max(0)
        regimes = mb.get("regimes", {})
        regimes["gc_flash"] = payload["gc_flash_max_batch"]["max_batch"]
        mb["regimes"] = regimes
        if "probes_mib" in mb:
            mb["probes_mib"]["gc_flash"] = payload["gc_flash_max_batch"].get("probes_mib", {})
        write_json(MAX_BS_JSON, mb)
    payload["fp32_no_tf32"] = fp32_no_tf32(0)
    attention_micro()
    write_json(out, payload)


if __name__ == "__main__":
    main()