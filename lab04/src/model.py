"""Decoder-only GPT (lab01 layout) z RMSNorm, SwiGLU, RoPE i wyborem attention."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import AttnKind, ModelConfig


class RMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    norm = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(norm + self.eps) * self.weight.float()
    return y.type_as(x)


def _rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
  half = x.shape[-1] // 2
  x1, x2 = x[..., :half], x[..., half:]
  return torch.cat([-x2, x1], dim=-1)


def apply_rope_bhtd(
  x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
  """x: (B, H, T, D); cos/sin: (T, D/2) fp32 buffers."""
  cos = cos.to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
  sin = sin.to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
  t = x.size(2)
  cos = cos[:, :, :t, :]
  sin = sin[:, :, :t, :]
  half = x.shape[-1] // 2
  x1 = x[..., :half]
  x2 = x[..., half:]
  rx1 = x1 * cos - x2 * sin
  rx2 = x2 * cos + x1 * sin
  return torch.cat([rx1, rx2], dim=-1)


def apply_rope_bthd(
  x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
  """x: (B, T, H, D)."""
  x2 = x.permute(0, 2, 1, 3)  # (B, H, T, D)
  y = apply_rope_bhtd(x2, cos, sin)
  return y.permute(0, 2, 1, 3)


class SwiGLU(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    self.w1 = nn.Linear(config.n_embd, config.n_ff, bias=False)
    self.w2 = nn.Linear(config.n_embd, config.n_ff, bias=False)
    self.w3 = nn.Linear(config.n_ff, config.n_embd, bias=False)
    self.drop = nn.Dropout(config.dropout)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class CausalSelfAttention(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    assert config.n_embd % config.n_head == 0
    self.n_head = config.n_head
    self.head_dim = config.n_embd // config.n_head
    self.attn_kind: AttnKind = config.attn
    self.window_size = config.window_size
    self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
    self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
    self.attn_drop = nn.Dropout(config.dropout)
    self.resid_drop = nn.Dropout(config.dropout)
    self.register_buffer(
      "mask",
      torch.tril(torch.ones(config.block_size, config.block_size)).view(
        1, 1, config.block_size, config.block_size
      ),
    )

  def forward(
    self,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
  ) -> torch.Tensor:
    b, t, c = x.size()
    if self.attn_kind in ("flash", "window"):
      from flash_attn import flash_attn_func

      qkv = self.qkv(x).reshape(b, t, 3, self.n_head, self.head_dim)
      q, k, v = qkv.unbind(2)
      q = apply_rope_bthd(q, cos, sin)
      k = apply_rope_bthd(k, cos, sin)
      if self.attn_kind == "window":
        if self.window_size is None or self.window_size < 1:
          raise ValueError("window attention wymaga window_size")
        wsize = (self.window_size - 1, 0)
      else:
        wsize = (-1, -1)
      drop_p = self.attn_drop.p if self.training else 0.0
      y = flash_attn_func(q, k, v, dropout_p=drop_p, causal=True, window_size=wsize)
      y = y.reshape(b, t, c)
      return self.resid_drop(self.proj(y))

    qkv = self.qkv(x).reshape(b, t, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    q = apply_rope_bhtd(q, cos, sin)
    k = apply_rope_bhtd(k, cos, sin)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
    m = self.mask[:, :, :t, :t]
    if self.window_size is not None:
      idx = torch.arange(t, device=x.device)
      local = (idx.view(-1, 1) - idx.view(1, -1)) < self.window_size
      m = m * local.view(1, 1, t, t)
    att = att.masked_fill(m == 0, float("-inf"))
    att = F.softmax(att, dim=-1)
    att = self.attn_drop(att)
    y = att @ v
    y = y.transpose(1, 2).contiguous().view(b, t, c)
    return self.resid_drop(self.proj(y))


class Block(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    self.norm1 = RMSNorm(config.n_embd)
    self.attn = CausalSelfAttention(config)
    self.norm2 = RMSNorm(config.n_embd)
    self.mlp = SwiGLU(config)

  def forward(
    self,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
  ) -> torch.Tensor:
    x = x + self.attn(self.norm1(x), cos, sin)
    x = x + self.mlp(self.norm2(x))
    return x


def _build_rope_cache(block_size: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
  half = head_dim // 2
  inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
  pos = torch.arange(block_size, dtype=torch.float32)
  freqs = torch.outer(pos, inv_freq)
  return freqs.cos(), freqs.sin()


class GPT(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    self.config = config
    self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
    self.drop = nn.Dropout(config.dropout)
    self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
    self.norm_f = RMSNorm(config.n_embd)
    self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
    self.lm_head.weight = self.tok_emb.weight
    cos, sin = _build_rope_cache(config.block_size, config.n_embd // config.n_head)
    self.register_buffer("rope_cos", cos, persistent=False)
    self.register_buffer("rope_sin", sin, persistent=False)
    self.gradient_checkpointing = False
    self.apply(self._init_weights)
    self._rescale_residual_proj()

  def _init_weights(self, module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
      torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
      if module.bias is not None:
        torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
      torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

  def _rescale_residual_proj(self) -> None:
    scale = 0.02 / math.sqrt(2 * self.config.n_layer)
    for block in self.blocks:
      torch.nn.init.normal_(block.attn.proj.weight, mean=0.0, std=scale)
      torch.nn.init.normal_(block.mlp.w3.weight, mean=0.0, std=scale)

  def gradient_checkpointing_enable(self) -> None:
    self.gradient_checkpointing = True

  def forward(
    self,
    idx: torch.Tensor,
    targets: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    b, t = idx.size()
    if t > self.config.block_size:
      raise ValueError(f"sequence length {t} > block_size {self.config.block_size}")
    x = self.drop(self.tok_emb(idx))
    cos, sin = self.rope_cos, self.rope_sin
    for block in self.blocks:
      if self.gradient_checkpointing and self.training:
        x = torch.utils.checkpoint.checkpoint(
          block, x, cos, sin, use_reentrant=False
        )
      else:
        x = block(x, cos, sin)
    x = self.norm_f(x)
    logits = self.lm_head(x)
    loss = None
    if targets is not None:
      loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    return logits, loss


def build_model(cfg: ModelConfig, *, grad_checkpointing: bool = False) -> GPT:
  m = GPT(cfg)
  if grad_checkpointing:
    m.gradient_checkpointing_enable()
  return m


def count_parameters(model: GPT) -> int:
  return sum(p.numel() for p in model.parameters() if p.requires_grad)