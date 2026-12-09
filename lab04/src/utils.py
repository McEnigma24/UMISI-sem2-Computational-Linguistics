"""Wspólne narzędzia dla lab04."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent  # lab04/src
DATA_DIR = ROOT / "data"
BINS_DIR = DATA_DIR / "bins"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
CHECKPOINTS_DIR = ROOT / "checkpoints"
INIT_CKPT = CHECKPOINTS_DIR / "init_seed42.pt"
MAX_BS_JSON = RESULTS_DIR / "max_bs.json"
RUNS_DIR = ROOT / "runs"

MEM_BUDGET_GIB = 10.5


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def timer() -> float:
    return time.perf_counter()


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def apply_memory_budget(device: torch.device) -> float:
    """Twardy limit ~10.5 GiB na proces (bez spill do RAM)."""
    if not device.type == "cuda":
        return 0.0
    total = torch.cuda.get_device_properties(device).total_memory
    budget_bytes = MEM_BUDGET_GIB * (2**30)
    fraction = min(1.0, budget_bytes / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    return MEM_BUDGET_GIB


def set_gpu(gpu: int) -> torch.device:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA niedostępne")
    device = torch.device("cuda:0")
    apply_memory_budget(device)
    return device


def apply_precision(mode: str) -> None:
    if mode == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif mode == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif mode == "bf16":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        raise ValueError(mode)


def param_groups_weight_decay(model: torch.nn.Module, wd: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or name.endswith("bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0},
    ]