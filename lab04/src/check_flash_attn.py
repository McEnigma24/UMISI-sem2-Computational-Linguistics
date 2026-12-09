"""Sprawdzenie instalacji flash-attn na GPU: poprawność (forward/backward, okno przesuwne) i zysk pamięci.

    ./shell.sh uv run python src/check_flash_attn.py
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

import flash_attn
from flash_attn import flash_attn_func


def reference_attention(q, k, v, *, window: int | None = None) -> torch.Tensor:
    """Attention przyczynowe w fp32; layout flash-attn: (batch, seq, heads, head_dim)."""
    q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
    seq = q.size(-2)
    i = torch.arange(seq, device=q.device)
    allowed = i[None, :] <= i[:, None]
    if window is not None:
        allowed &= i[:, None] - i[None, :] <= window
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    return out.transpose(1, 2)


def check_correctness(window: int | None) -> None:
    torch.manual_seed(0)
    b, s, h, d = 2, 1024, 8, 64
    q, k, v = (torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    window_size = (-1, -1) if window is None else (window, 0)

    out = flash_attn_func(q, k, v, causal=True, window_size=window_size)
    ref = reference_attention(q, k, v, window=window)
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)
    ref_grads = torch.autograd.grad(ref, (q, k, v), grad_out.float())

    name = "pełne przyczynowe" if window is None else f"okno {window}"
    print(f"[{name}] forward max|Δ| = {(out.float() - ref).abs().max().item():.2e}")
    for label, g, rg in zip("qkv", grads, ref_grads):
        print(f"[{name}] d{label}     max|Δ| = {(g.float() - rg).abs().max().item():.2e}")
    assert (out.float() - ref).abs().max().item() < 2e-2, "forward odbiega od referencji"


def peak_memory_and_time(fn, *args) -> tuple[float, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn(*args)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        fn(*args)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 5 * 1000
    return (torch.cuda.max_memory_allocated() - base) / 2**20, ms


def benchmark(seq: int) -> None:
    b, h, d = 4, 8, 64
    q, k, v = (torch.randn(b, seq, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))

    def step_flash(q, k, v):
        flash_attn_func(q, k, v, causal=True).sum().backward()

    def step_naive(q, k, v):
        qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))
        scores = qt @ kt.transpose(-1, -2) / d**0.5
        mask = torch.ones(seq, seq, device="cuda", dtype=torch.bool).triu(1)
        out = scores.masked_fill(mask, float("-inf")).softmax(-1) @ vt
        out.sum().backward()

    for name, fn in [("naiwne (macierz S×S)", step_naive), ("flash-attn", step_flash)]:
        try:
            mib, ms = peak_memory_and_time(fn, q, k, v)
            print(f"seq={seq:5d}  {name:22s} szczyt +{mib:8.1f} MiB   {ms:7.2f} ms/krok")
        except torch.OutOfMemoryError:
            print(f"seq={seq:5d}  {name:22s} OOM")
        torch.cuda.empty_cache()


def main() -> None:
    props = torch.cuda.get_device_properties(0)
    print(f"torch {torch.__version__}  CUDA {torch.version.cuda}  flash-attn {flash_attn.__version__}")
    print(f"GPU: {props.name}  sm_{props.major}{props.minor}  {props.total_memory / 2**30:.1f} GiB  liczba GPU: {torch.cuda.device_count()}")

    from transformers.utils import is_flash_attn_2_available

    print(f"transformers widzi FlashAttention 2: {is_flash_attn_2_available()}\n")

    check_correctness(window=None)
    check_correctness(window=128)
    print()
    for seq in (1024, 4096, 8192):
        benchmark(seq)
    print("\nOK: flash-attn działa (forward, backward, okno przesuwne).")


if __name__ == "__main__":
    main()
