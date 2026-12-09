"""Testy równoważności attention + RoPE + krótki smoke każdego reżimu."""

from __future__ import annotations

import sys

import torch
from torch.amp import autocast

from config import ModelConfig, RunConfig
from model import GPT, _build_rope_cache, apply_rope_bhtd
from train import train_run
from utils import INIT_CKPT, set_gpu, set_seed


def test_rope_relative_position(device: torch.device) -> None:
    head_dim = 64
    t = 128
    cos, sin = _build_rope_cache(t, head_dim)
    cos, sin = cos.to(device), sin.to(device)
    q0 = torch.randn(1, 1, 1, head_dim, device=device)
    k0 = torch.randn(1, 1, 1, head_dim, device=device)

    def score_at(i: int, j: int) -> torch.Tensor:
        q = torch.zeros(1, 1, t, head_dim, device=device)
        k = torch.zeros(1, 1, t, head_dim, device=device)
        q[:, :, i, :] = q0
        k[:, :, j, :] = k0
        qr = apply_rope_bhtd(q, cos, sin)
        kr = apply_rope_bhtd(k, cos, sin)
        return (qr[:, :, i, :] * kr[:, :, j, :]).sum(-1)

    i, j, shift = 20, 12, 17
    s1 = score_at(i, j)
    s2 = score_at(i + shift, j + shift)
    assert (s1 - s2).abs().max().item() < 1e-4
    print("OK: RoPE relative position")


def equivalence(device: torch.device) -> None:
    set_seed(0)
    state = GPT(ModelConfig(attn="naive")).state_dict()
    b, t = 2, 512
    x = torch.randint(0, 5000, (b, t), device=device)
    y = x.clone()

    m1 = GPT(ModelConfig(attn="naive")).to(device)
    m1.load_state_dict(state)
    m2 = GPT(ModelConfig(attn="flash")).to(device)
    m2.load_state_dict(state)
    with autocast("cuda", dtype=torch.bfloat16):
        _, l1 = m1(x, y)
        _, l2 = m2(x, y)
    assert (l1 - l2).abs().item() < 0.08, f"naive vs flash: {l1} vs {l2}"

    m3 = GPT(ModelConfig(attn="window", window_size=1024)).to(device)
    m3.load_state_dict(state)
    with autocast("cuda", dtype=torch.bfloat16):
        _, l3 = m3(x, y)
    assert (l1 - l3).abs().item() < 0.08, "window>=T vs full"

    m4 = GPT(ModelConfig(attn="naive")).to(device)
    m5 = GPT(ModelConfig(attn="naive")).to(device)
    m4.load_state_dict(state)
    m5.load_state_dict(state)
    m5.gradient_checkpointing_enable()
    m4.train()
    m5.train()
    with autocast("cuda", dtype=torch.bfloat16):
        _, la = m4(x, y)
        m4.zero_grad()
        la.backward()
        _, lb = m5(x, y)
        m5.zero_grad()
        lb.backward()
    diffs = []
    for p4, p5 in zip(m4.parameters(), m5.parameters()):
        if p4.grad is not None and p5.grad is not None:
            diffs.append((p4.grad - p5.grad).abs().max().item())
    assert max(diffs) < 0.25, f"GC grad diff {max(diffs)}"
    print("OK: equivalence (naive/flash/window/GC)")


def smoke_runs() -> None:
    for tag, prec, attn, win, gc in [
        ("smoke-tf32", "tf32", "naive", None, False),
        ("smoke-bf16", "bf16", "naive", None, False),
        ("smoke-flash", "bf16", "flash", None, False),
        ("smoke-win", "bf16", "window", 256, False),
        ("smoke-gc", "bf16", "naive", None, True),
    ]:
        train_run(
            RunConfig(
                tag=tag,
                precision=prec,  # type: ignore[arg-type]
                attn=attn,  # type: ignore[arg-type]
                window_size=win,
                grad_checkpointing=gc,
                batch_size=2,
                gpu=0,
                smoke=True,
                max_steps=200,
            )
        )
    print("OK: smoke 200-step runs")


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA wymagane", file=sys.stderr)
        sys.exit(1)
    if not INIT_CKPT.is_file():
        raise SystemExit(f"Brak {INIT_CKPT}")
    set_gpu(0)
    device = torch.device("cuda:0")
    test_rope_relative_position(device)
    equivalence(device)
    smoke_runs()


if __name__ == "__main__":
    main()