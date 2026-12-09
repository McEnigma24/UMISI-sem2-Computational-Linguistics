"""WikiText-103 (GPT-2 BPE) → uint16 bins + batchowanie po nie nakładających się blokach."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import GPT2TokenizerFast

from config import TrainConfig
from utils import BINS_DIR, RAW_DIR, read_json, write_json

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-103-raw-v1"
VOCAB_SIZE = 50257
WIKI_MARKUP = (("@-@", "-"), ("@,@", ","), ("@.@", "."))
_FLUSH = 500_000
META_PATH = BINS_DIR / "meta.json"


def clean_line(line: str) -> str:
    s = line.strip()
    if not s:
        return ""
    for old, new in WIKI_MARKUP:
        s = s.replace(old, new)
    return s


def _tokenizer() -> GPT2TokenizerFast:
    local = DATA_DIR / "tokenizers" / "gpt2"
    if local.is_dir():
        return GPT2TokenizerFast.from_pretrained(str(local))
    return GPT2TokenizerFast.from_pretrained("gpt2")


def _ensure_tokenizer_cached() -> None:
    local = DATA_DIR / "tokenizers" / "gpt2"
    if not local.is_dir():
        local.parent.mkdir(parents=True, exist_ok=True)
        GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(str(local))


def prepare_raw(force: bool = False) -> dict[str, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": RAW_DIR / "train.txt",
        "validation": RAW_DIR / "valid.txt",
        "test": RAW_DIR / "test.txt",
    }
    if not force and all(p.exists() for p in paths.values()):
        return paths

    ds = load_dataset(WIKITEXT_DATASET, WIKITEXT_CONFIG)
    stats: dict[str, dict[str, int]] = {}
    for split, path in paths.items():
        hf_split = "validation" if split == "validation" else split
        n_lines = nbytes = 0
        with path.open("w", encoding="utf-8") as f:
            for row in ds[hf_split]:
                line = clean_line(row["text"])
                if not line:
                    continue
                f.write(line + "\n")
                n_lines += 1
                nbytes += len(line.encode("utf-8")) + 1
        stats[split] = {"lines": n_lines, "bytes": nbytes}
        print(f"[data] {path.name}: {n_lines} linii, {nbytes / 1e6:.1f} MB")

    write_json(
        RAW_DIR / "meta.json",
        {"dataset": WIKITEXT_DATASET, "config": WIKITEXT_CONFIG, "stats": stats},
    )
    return paths


def encode_split(split: str, force: bool = False) -> tuple[Path, int]:
    name = {"validation": "valid", "valid": "valid"}.get(split, split)
    out = BINS_DIR / f"{name}.bin"
    if out.exists() and not force:
        n = out.stat().st_size // 2
        return out, int(n)

    prepare_raw(force=False)
    _ensure_tokenizer_cached()
    tok = _tokenizer()
    eos = int(tok.eos_token_id)

    src = RAW_DIR / f"{name}.txt"
    BINS_DIR.mkdir(parents=True, exist_ok=True)
    ids: list[int] = []
    total = 0
    max_id = 0

    with out.open("wb") as fout:
        with src.open(encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                row = tok.encode(line, add_special_tokens=False)
                if not row or row[-1] != eos:
                    row = row + [eos]
                ids.extend(row)
                if len(ids) >= _FLUSH:
                    max_id = max(max_id, max(ids))
                    if max_id >= 65536:
                        raise ValueError(f"id {max_id} > uint16")
                    np.array(ids, dtype=np.uint16).tofile(fout)
                    total += len(ids)
                    ids.clear()
        if ids:
            max_id = max(max_id, max(ids))
            if max_id >= 65536:
                raise ValueError(f"id {max_id} > uint16")
            np.array(ids, dtype=np.uint16).tofile(fout)
            total += len(ids)

    print(f"[data] {out.name}: {total:,} tokenów")
    return out, total


def prepare_bins(force: bool = False) -> dict:
    if force or not META_PATH.is_file():
        splits = {}
        for split in ("train", "validation", "test"):
            path, n = encode_split(split, force=force)
            splits[split] = {"path": str(path), "num_tokens": n}
        meta = {
            "dataset": WIKITEXT_DATASET,
            "config": WIKITEXT_CONFIG,
            "tokenizer": "gpt2",
            "vocab_size": VOCAB_SIZE,
            "splits": splits,
        }
        write_json(META_PATH, meta)
    return read_json(META_PATH)


def load_memmap(split: str) -> np.memmap:
    name = {"validation": "valid", "valid": "valid"}.get(split, split)
    path = BINS_DIR / f"{name}.bin"
    if not path.is_file():
        prepare_bins()
    return np.memmap(path, dtype=np.uint16, mode="r")


def num_blocks(n_tokens: int, block_size: int) -> int:
    return max(0, (n_tokens - 1) // block_size)


class BlockEpochSampler:
    """Jedna epoka = wszystkie bloki w ustalonej permutacji (seed)."""

    def __init__(self, n_tokens: int, block_size: int, batch_size: int, seed: int = 42) -> None:
        self.block_size = block_size
        self.batch_size = batch_size
        self.n_blocks = num_blocks(n_tokens, block_size)
        g = torch.Generator()
        g.manual_seed(seed)
        self.perm = torch.randperm(self.n_blocks, generator=g)
        self.steps = (self.n_blocks + batch_size - 1) // batch_size

    def batch_block_ids(self, step: int) -> list[int]:
        start = step * self.batch_size
        end = min(start + self.batch_size, self.n_blocks)
        return [int(self.perm[i]) for i in range(start, end)]


def blocks_to_batch(
    data: np.memmap,
    block_ids: list[int],
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for bi in block_ids:
        start = bi * block_size
        x = torch.from_numpy(data[start : start + block_size].astype(np.int64))
        y = torch.from_numpy(data[start + 1 : start + block_size + 1].astype(np.int64))
        xs.append(x)
        ys.append(y)
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def warmup_steps(total_steps: int, train_cfg: TrainConfig) -> int:
    return max(1, int(total_steps * train_cfg.warmup_frac))


def cosine_lr(
    step: int,
    warmup: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    import math

    if step < warmup:
        return base_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * decay


def main(force: bool = False) -> None:
    meta = prepare_bins(force=force)
    print(f"train tokens: {meta['splits']['train']['num_tokens']:,}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(force=ap.parse_args().force)