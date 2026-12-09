"""Presety modelu, treningu i pojedynczego runu (bez env-varów)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Precision = Literal["fp32", "tf32", "bf16"]
AttnKind = Literal["naive", "flash", "window"]


@dataclass(frozen=True)
class ModelConfig:
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 512
    n_ff: int = 1344
    block_size: int = 1024
    dropout: float = 0.1
    vocab_size: int = 50257
    attn: AttnKind = "naive"
    window_size: int | None = None

    @property
    def n_params_approx(self) -> int:
        v, d, ff, L = self.vocab_size, self.n_embd, self.n_ff, self.n_layer
        emb = v * d
        attn = 4 * d * d
        swiglu = 3 * d * ff
        norms = 0
        block = attn + swiglu + norms
        return emb + L * block + d


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 6e-4
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_frac: float = 0.02
    min_lr_ratio: float = 0.1
    seed: int = 42
    log_interval: int = 50


@dataclass
class RunConfig:
    tag: str
    precision: Precision = "tf32"
    attn: AttnKind = "naive"
    window_size: int | None = None
    grad_checkpointing: bool = False
    batch_size: int = 8
    gpu: int = 0
    needs_free_gpu: bool = False
    use_max_batch: bool = False
    max_steps: int | None = None
    smoke: bool = False

    def model_config(self) -> ModelConfig:
        return ModelConfig(attn=self.attn, window_size=self.window_size)

    def to_dict(self) -> dict:
        return asdict(self)


# Reżimy do wyszukiwania max batch (kolejność: baseline TF32 pierwszy)
REGIME_SPECS: list[dict] = [
    {"key": "tf32", "precision": "tf32", "attn": "naive", "window_size": None, "grad_checkpointing": False},
    {"key": "bf16", "precision": "bf16", "attn": "naive", "window_size": None, "grad_checkpointing": False},
    {"key": "flash", "precision": "bf16", "attn": "flash", "window_size": None, "grad_checkpointing": False},
    {"key": "window256", "precision": "bf16", "attn": "window", "window_size": 256, "grad_checkpointing": False},
    {"key": "gc", "precision": "bf16", "attn": "naive", "window_size": None, "grad_checkpointing": True},
    {"key": "gc_flash", "precision": "bf16", "attn": "flash", "window_size": None, "grad_checkpointing": True},
]