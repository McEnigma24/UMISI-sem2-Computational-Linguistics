"""Generator tabel, wykresów i makr LaTeX do report/raport.pdf."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TrainConfig
from data import BlockEpochSampler, cosine_lr, load_memmap, warmup_steps
from utils import MEM_BUDGET_GIB, RESULTS_DIR, read_json

REPORT = Path(__file__).resolve().parents[1] / "report"
GEN = REPORT / "generated"
FIG = GEN / "figures"

REGIME_LABELS = {
    "tf32": "TF32",
    "bf16": "BF16",
    "flash": "FlashAttn",
    "window256": "win-256",
    "gc": "GC",
    "gc_flash": "GC+FA",
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def collect() -> pd.DataFrame:
    rows = []
    for p in sorted(RESULTS_DIR.glob("*/result.json")):
        if p.parent.name.startswith("smoke") or p.parent.name.startswith("prof"):
            continue
        d = read_json(p)
        ev_val = d.get("eval", {}).get("validation", {})
        ev_test = d.get("eval", {}).get("test", {})
        rows.append(
            {
                "tag": p.parent.name,
                "precision": d.get("precision"),
                "attn": d.get("attn"),
                "window": d.get("window_size"),
                "gc": d.get("grad_checkpointing"),
                "batch": d.get("batch_size"),
                "use_max": d.get("use_max_batch"),
                "step_ms": d.get("mean_step_ms_steps_11_30"),
                "epoch_s": d.get("epoch_wall_seconds"),
                "peak_mib": d.get("peak_gpu_mem_mib"),
                "budget_ok": d.get("budget_ok"),
                "val_ppl": ev_val.get("perplexity"),
                "test_ppl": ev_test.get("perplexity"),
                "tokens_per_s": d.get("tokens_per_second"),
                "n_params": d.get("n_params"),
            }
        )
    return pd.DataFrame(rows)


def arch_table_tex() -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering\small",
        r"\caption{Model z lab01 vs. wariant LLaMA-style użyty w lab04 (identyczny we wszystkich reżimach).}",
        r"\begin{tabular}{@{}lll@{}}",
        r"\toprule",
        r"Element & Lab01 GPT & Ten eksperyment \\",
        r"\midrule",
        r"Normalizacja & Pre-LayerNorm & Pre-RMSNorm (fp32) \\",
        r"FFN & GELU, $d_\mathrm{ff}{=}2048$ & SwiGLU, $d_\mathrm{ff}{=}1344$ \\",
        r"Pozycja & Learned pos.\ emb. & RoPE ($\theta{=}10^4$) \\",
        r"Kontekst & 256 & 1024 \\",
        r"Warstwy / głowy / $d$ & 6 / 8 / 512 & 6 / 8 / 512 \\",
        r"Parametry & $\sim$45{,}M (LN+GELU) & $\sim$44{,}M (tied emb.) \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def max_bs_table() -> str:
    mb = read_json(RESULTS_DIR / "max_bs.json")
    lines = [
        r"\begin{table}[H]",
        r"\centering\small",
        rf"\caption{{Maksymalny batch przy limicie {MEM_BUDGET_GIB:.1f}\,GiB na proces (GPU0, pełny krok).}}",
        r"\begin{tabular}{@{}lr@{}}",
        r"\toprule",
        r"Reżim & Max batch \\",
        r"\midrule",
        rf"TF32 (bazowy $B_0$) & {mb['baseline_batch']} \\",
    ]
    labels = {
        "bf16": "BF16 autocast",
        "flash": "BF16 + FlashAttention",
        "window256": "BF16 + okno 256",
        "gc": "BF16 + gradient checkpointing",
        "gc_flash": "BF16 + FA + GC",
    }
    for k, lab in labels.items():
        if k in mb.get("regimes", {}):
            lines.append(f"{lab} & {mb['regimes'][k]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def phase_table(prof: dict, b0: int) -> str:
    rows = prof.get("regimes", {})
    body = []
    for key, lab in REGIME_LABELS.items():
        if key not in rows:
            continue
        r = rows[key]
        body.append(
            f"{lab} & {r.get('forward_delta_mib', r.get('forward_peak_mib', 0)):.0f} & "
            f"{r.get('backward_delta_mib', r.get('backward_peak_mib', 0)):.0f} & "
            f"{r.get('step_delta_mib', r.get('step_peak_mib', 0)):.0f} \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering\footnotesize",
            rf"\caption{{Pamięć faz kroku przy $B_0={b0}$ (MiB ponad stan statyczny).}}",
            r"\begin{tabular}{@{}lrrr@{}}",
            r"\toprule",
            r"Reżim & Forward $\Delta$ & Backward $\Delta$ & Cały krok $\Delta$ \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def plot_lr_schedule(total_steps: int) -> None:
    tc = TrainConfig()
    w = warmup_steps(total_steps, tc)
    min_lr = tc.lr * tc.min_lr_ratio
    steps = np.arange(0, total_steps)
    lrs = [cosine_lr(int(s), w, total_steps, tc.lr, min_lr) for s in steps]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(steps / total_steps, lrs, color="darkorange")
    ax.axvline(w / total_steps, color="gray", ls="--", lw=0.8, label="koniec warmupu (2\%)")
    ax.set_xlabel("postęp epoki")
    ax.set_ylabel("learning rate")
    ax.set_title("Harmonogram LR (warmup liniowy + cosine do 10\% lr)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "lr_schedule.pdf")
    plt.close()


def plot_max_bs_and_peaks(mb: dict, prof: dict | None) -> None:
    regimes = mb.get("regimes", {})
    keys = [k for k in ("tf32", "bf16", "flash", "window256", "gc", "gc_flash") if k in regimes]
    labels = [REGIME_LABELS.get(k, k) for k in keys]
    maxbs = [regimes[k] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(keys))
    axes[0].bar(x, maxbs, color="steelblue")
    axes[0].set_xticks(x, labels, rotation=30, ha="right")
    axes[0].set_ylabel("max batch")
    axes[0].set_title("Maksymalny batch (limit pamięci)")
    if prof and "regimes" in prof:
        peaks = [prof["regimes"][k].get("step_peak_mib", 0) for k in keys if k in prof["regimes"]]
        keys2 = [k for k in keys if k in prof["regimes"]]
        x2 = np.arange(len(keys2))
        axes[1].bar(x2, peaks, color="teal", alpha=0.85)
        axes[1].axhline(MEM_BUDGET_GIB * 1024, color="red", ls="--", lw=1, label=f"limit {MEM_BUDGET_GIB} GiB")
        axes[1].set_xticks(x2, [REGIME_LABELS.get(k, k) for k in keys2], rotation=30, ha="right")
        axes[1].set_ylabel("peak MiB (krok, $B_0$)")
        axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "maxbs_and_peak.pdf")
    plt.close()


def plot_probes(mb: dict) -> None:
    probes = mb.get("probes_mib", {})
    if not probes:
        return
    n = len(probes)
    cols = 2
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8, 2.8 * rows))
    axes = np.atleast_1d(axes).flatten()
    limit_mib = MEM_BUDGET_GIB * 1024
    for ax, (key, pts) in zip(axes, sorted(probes.items())):
        if not pts:
            ax.set_visible(False)
            continue
        xs = sorted(int(b) for b in pts.keys())
        ys = [pts[str(b)] for b in xs]
        ax.plot(xs, ys, "o-", ms=4)
        ax.axhline(limit_mib, color="red", ls="--", lw=0.8)
        ax.set_title(REGIME_LABELS.get(key, key), fontsize=9)
        ax.set_xlabel("batch")
        ax.set_ylabel("peak MiB")
    for j in range(len(probes), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Sonda pamięci vs. batch (20 kroków treningowych)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "mem_vs_batch.pdf")
    plt.close()


def plot_phase_bars(prof: dict) -> None:
    keys = [k for k in REGIME_LABELS if k in prof.get("regimes", {})]
    if not keys:
        return
    labels = [REGIME_LABELS[k] for k in keys]
    fwd = [prof["regimes"][k].get("forward_delta_mib", 0) for k in keys]
    bwd = [prof["regimes"][k].get("backward_delta_mib", 0) for k in keys]
    full = [prof["regimes"][k].get("step_delta_mib", 0) for k in keys]
    x = np.arange(len(keys))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(x - w, fwd, width=w, label="forward $\\Delta$")
    ax.bar(x, bwd, width=w, label="backward $\\Delta$")
    ax.bar(x + w, full, width=w, label="krok $\\Delta$")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("MiB ponad stan statyczny")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "mem_phases.pdf")
    plt.close()


def plot_timing_throughput(df: pd.DataFrame) -> None:
    if df.empty:
        return
    d = df.copy()
    d["variant"] = d["tag"].str.replace("-max", " (max)", regex=False).str.replace("-b0", " ($B_0$)", regex=False)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    x = np.arange(len(d))
    axes[0].bar(x, d["step_ms"], color="coral")
    axes[0].set_xticks(x, d["tag"], rotation=60, ha="right", fontsize=7)
    axes[0].set_ylabel("ms / krok (śr. kroki 21–40)")
    axes[1].bar(x, d["tokens_per_s"] / 1000, color="seagreen")
    axes[1].set_xticks(x, d["tag"], rotation=60, ha="right", fontsize=7)
    axes[1].set_ylabel("tys. tokenów/s")
    axes[2].bar(x, d["epoch_s"] / 60, color="slateblue")
    axes[2].set_xticks(x, d["tag"], rotation=60, ha="right", fontsize=7)
    axes[2].set_ylabel("min / epoka")
    fig.tight_layout()
    fig.savefig(FIG / "timing.pdf")
    plt.close()


def plot_ppl_compare(df: pd.DataFrame) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, color in [("val_ppl", "steelblue"), ("test_ppl", "darkgreen")]:
        ax.scatter(df["batch"], df[name], s=55, label=name.replace("_", " "), alpha=0.85)
    for _, r in df.iterrows():
        ax.annotate(r["tag"], (r["batch"], r["val_ppl"]), fontsize=6, alpha=0.8)
    ax.set_xlabel("batch size")
    ax.set_ylabel("perplexity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "ppl_vs_batch.pdf")
    plt.close()


def plot_loss_tokens() -> None:
    series = {}
    for p in sorted(RESULTS_DIR.glob("*/train.csv")):
        tag = p.parent.name
        if tag.startswith("smoke") or tag.startswith("prof"):
            continue
        try:
            tdf = pd.read_csv(p)
        except Exception:
            continue
        if "tokens" not in tdf.columns:
            tdf["tokens"] = tdf["step"] * 1024
        series[tag] = tdf
    if not series:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for tag, tdf in series.items():
        ax.plot(tdf["tokens"] / 1e6, tdf["loss"], lw=0.9, alpha=0.8, label=tag)
    ax.set_xlabel("tokeny (mln)")
    ax.set_ylabel("train loss")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "loss_vs_tokens.pdf")
    plt.close()


def plot_window_tradeoff(df: pd.DataFrame) -> None:
    wdf = df[df["tag"].str.contains("win")].copy()
    if wdf.empty:
        return
    wdf["wsize"] = wdf["window"].fillna(1024)
    wdf = wdf.sort_values("wsize")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    axes[0].plot(wdf["wsize"], wdf["val_ppl"], "o-", color="steelblue")
    axes[0].set_xlabel("rozmiar okna")
    axes[0].set_ylabel("val PPL")
    axes[0].set_xscale("log", base=2)
    axes[1].plot(wdf["wsize"], wdf["step_ms"], "o-", color="coral")
    axes[1].set_xlabel("rozmiar okna")
    axes[1].set_ylabel("ms / krok")
    axes[1].set_xscale("log", base=2)
    fig.tight_layout()
    fig.savefig(FIG / "window_tradeoff.pdf")
    plt.close()


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(GEN / "results_summary.csv", index=False)
    _write(GEN / "arch_table.tex", arch_table_tex())

    mb_path = RESULTS_DIR / "max_bs.json"
    mb = read_json(mb_path) if mb_path.is_file() else {}
    prof_path = RESULTS_DIR / "memprof" / "phase_peaks.json"
    prof = read_json(prof_path) if prof_path.is_file() else None

    if mb:
        _write(GEN / "max_bs_table.tex", max_bs_table())
        plot_max_bs_and_peaks(mb, prof)
        plot_probes(mb)

    if prof:
        _write(GEN / "phase_table.tex", phase_table(prof, int(mb.get("baseline_batch", 0))))
        plot_phase_bars(prof)

    b0 = int(mb.get("baseline_batch", 8))
    train_len = len(load_memmap("train"))
    epoch_steps = BlockEpochSampler(train_len, 1024, b0, seed=42).steps
    plot_lr_schedule(epoch_steps)

    _write(
        GEN / "results_macros.tex",
        "\n".join(
            [
                rf"\newcommand{{\resBzero}}{{{mb.get('baseline_batch', '?')}}}",
                rf"\newcommand{{\resNruns}}{{{len(df)}}}",
                rf"\newcommand{{\resMemBudget}}{{{MEM_BUDGET_GIB:.1f}}}",
            ]
        )
        + "\n",
    )

    body = []
    for _, r in df.sort_values("val_ppl", na_position="last").iterrows():
        body.append(
            f"{r['tag']} & {int(r['batch'])} & {r['peak_mib']:.0f} & {r['step_ms']:.1f} & "
            f"{r['epoch_s']/60:.1f} & {r['val_ppl']:.2f} & {r['test_ppl']:.2f} \\\\"
        )
    _write(
        GEN / "results_table.tex",
        "\n".join(
            [
                r"\begin{table}[H]",
                r"\centering\footnotesize",
                r"\caption{Wyniki po jednej epoce (ewaluacja: fp32, naive attention).}",
                r"\begin{tabular}{@{}lrrrrrr@{}}",
                r"\toprule",
                r"Run & BS & Peak MiB & ms/krok & min/epoka & Val PPL & Test PPL \\",
                r"\midrule",
                *body,
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
                "",
            ]
        ),
    )

    if not df.empty:
        plot_timing_throughput(df)
        plot_ppl_compare(df)
        plot_window_tradeoff(df)
        d = df.sort_values("val_ppl")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(d["tag"], d["val_ppl"], color="steelblue")
        ax.set_xlabel("val perplexity")
        fig.tight_layout()
        fig.savefig(FIG / "val_ppl.pdf")
        plt.close()

    plot_loss_tokens()

    micro_path = RESULTS_DIR / "attention_micro.json"
    if micro_path.is_file():
        rows = read_json(micro_path)["rows"]
        seq = [r["seq"] for r in rows]
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
        ax[0].plot(seq, [r["naive_mib"] for r in rows], "o-", label="naive")
        ax[0].plot(seq, [r["flash_mib"] for r in rows], "o-", label="flash")
        ax[0].set_xlabel("seq")
        ax[0].set_ylabel("MiB")
        ax[0].legend()
        ax[1].plot(seq, [r["naive_ms"] for r in rows], "o-", label="naive")
        ax[1].plot(seq, [r["flash_ms"] for r in rows], "o-", label="flash")
        ax[1].set_xlabel("seq")
        ax[1].set_ylabel("ms")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(FIG / "attn_micro.pdf")
        plt.close()

    print(f"wygenerowano {GEN} ({len(df)} runów treningowych)")


if __name__ == "__main__":
    main()