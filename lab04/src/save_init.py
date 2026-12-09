"""Zapisuje wspólny checkpoint inicjalizacji (seed 42)."""

from __future__ import annotations

import torch

from config import ModelConfig
from model import GPT
from utils import CHECKPOINTS_DIR, INIT_CKPT, set_seed, write_json


def main() -> None:
    set_seed(42)
    cfg = ModelConfig(attn="naive")
    model = GPT(cfg)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_cfg": cfg.__dict__,
            "seed": 42,
        },
        INIT_CKPT,
    )
    write_json(
        CHECKPOINTS_DIR / "init_meta.json",
        {"path": str(INIT_CKPT), "n_params_approx": cfg.n_params_approx},
    )
    print(f"zapisano {INIT_CKPT}")


if __name__ == "__main__":
    main()