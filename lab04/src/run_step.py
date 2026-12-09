"""Wspólny krok treningowy dla train / find_max_bs / memprof."""

from __future__ import annotations

import torch
from torch.amp import autocast

from config import Precision
from data import BlockEpochSampler, blocks_to_batch, cosine_lr, load_memmap, warmup_steps
from config import ModelConfig, RunConfig, TrainConfig
from model import build_model
from utils import INIT_CKPT, apply_precision, read_json, set_gpu, set_seed, param_groups_weight_decay


def load_init_state(model: torch.nn.Module, device: torch.device) -> None:
    if not INIT_CKPT.is_file():
        raise FileNotFoundError(f"Brak {INIT_CKPT} — uruchom save_init.py")
    payload = torch.load(INIT_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])


def make_model(run: RunConfig, device: torch.device) -> torch.nn.Module:
    cfg = run.model_config()
    model = build_model(cfg, grad_checkpointing=run.grad_checkpointing).to(device)
    load_init_state(model, device)
    return model


def forward_backward(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    precision: Precision,
    grad_clip: float,
) -> float:
    opt.zero_grad(set_to_none=True)
    use_amp = precision == "bf16"
    with autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return float(loss.item())


def setup_run(run: RunConfig) -> tuple[torch.device, torch.nn.Module, torch.optim.Optimizer, BlockEpochSampler, TrainConfig]:
    device = set_gpu(run.gpu)
    apply_precision(run.precision)
    train_cfg = TrainConfig()
    if run.smoke:
        train_cfg = TrainConfig(warmup_frac=0.05, min_lr_ratio=0.1, log_interval=10)
    set_seed(train_cfg.seed)
    model = make_model(run, device)
    opt = torch.optim.AdamW(
        param_groups_weight_decay(model, train_cfg.weight_decay),
        lr=train_cfg.lr,
        betas=train_cfg.betas,
    )
    train_data = load_memmap("train")
    sampler = BlockEpochSampler(
        len(train_data),
        run.model_config().block_size,
        run.batch_size,
        seed=train_cfg.seed,
    )
    return device, model, opt, sampler, train_cfg


def lr_at_step(step: int, total_steps: int, train_cfg: TrainConfig) -> float:
    warmup = warmup_steps(total_steps, train_cfg)
    min_lr = train_cfg.lr * train_cfg.min_lr_ratio
    return cosine_lr(step, warmup, total_steps, train_cfg.lr, min_lr)