"""Ewaluacja perplexity — fp32, naive attention (dokładna maska okna)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import ModelConfig
from data import load_memmap, num_blocks
from model import GPT


@torch.no_grad()
def eval_split(ckpt_path: Path, splits: tuple[str, ...] = ("validation",), batch_size: int = 8) -> dict:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**payload["model_cfg"])
    eval_cfg = ModelConfig(
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        n_ff=cfg.n_ff,
        block_size=cfg.block_size,
        dropout=0.0,
        vocab_size=cfg.vocab_size,
        attn="naive",
        window_size=cfg.window_size,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT(eval_cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    out: dict[str, dict] = {}
    for split in splits:
        data = load_memmap(split)
        bs = cfg.block_size
        n_blk = num_blocks(len(data), bs)
        total_nll = 0.0
        total_tok = 0
        for start in range(0, n_blk, batch_size):
            ids = list(range(start, min(start + batch_size, n_blk)))
            xs, ys = [], []
            for bi in ids:
                s = bi * bs
                xs.append(torch.from_numpy(data[s : s + bs].astype(np.int64)))
                ys.append(torch.from_numpy(data[s + 1 : s + bs + 1].astype(np.int64)))
            x = torch.stack(xs).to(device)
            y = torch.stack(ys).to(device)
            logits, _ = model(x)
            nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
            total_nll += float(nll.item())
            total_tok += y.numel()
        mean_nll = total_nll / max(1, total_tok)
        out[split] = {
            "loss": mean_nll,
            "perplexity": math.exp(min(mean_nll, 700.0)),
            "num_tokens": total_tok,
        }
    return out


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    args = p.parse_args()
    print(eval_split(args.ckpt))


if __name__ == "__main__":
    main()