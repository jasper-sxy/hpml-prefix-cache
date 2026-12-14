"""Figures from realtrace/sweep_real.py's CSV.

    python realtrace/plot_real.py results/tables/realtrace/sweep.csv --out results/figures/realtrace

  hit_rate.png   token hit rate vs cache size, per trace (LRU, Belady and four policies)
  vs_lru.png     change against LRU in points vs cache size, per trace
  half_life.png  share of the LRU-to-Belady gap closed vs half-life, per trace and cache size
"""
import argparse
import collections
import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# categorical slots 1-4 of the default palette, fixed order; LRU and Belady are neutral references
STYLE = {
    "df30i": ("ours (half-life 30 s)", "#257de0", "o", "-"),
    "df300": ("half-life 300 s", "#f47230", "s", "-"),
    "s3fifo": ("S3-FIFO", "#00b894", "^", "-"),
    "slru75": ("segmented LRU 75%", "#f2a600", "D", "-"),
    "lru": ("LRU (vLLM)", INK2, None, "--"),
    "belady": ("Belady (offline ceiling)", INK, None, ":"),
}
TRACES = ["conversation", "toolagent", "synthetic"]


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def load(path):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        d[(r["trace"], r["policy"])][int(r["blocks"])] = float(r["hit_rate"])
    return d


def fig_hit_rate(d, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, tr in zip(axes, TRACES):
        for pol, (label, color, marker, ls) in STYLE.items():
            pts = sorted(d[(tr, pol)].items())
            ax.plot([b * 512 / 1e6 for b, _ in pts], [h * 100 for _, h in pts], color=color, ls=ls,
                    lw=2, marker=marker, ms=4, label=label)
        ax.set_xscale("log")
        ax.set_title(tr, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("cache size (M tokens, log scale)", color=INK2, fontsize=8)
        style_axes(ax)
    axes[0].set_ylabel("token hit rate (%)", color=INK2, fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hit_rate.png"), dpi=200)


def fig_vs_lru(d, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, tr in zip(axes, TRACES):
        lru = d[(tr, "lru")]
        ax.axhline(0, color=INK2, lw=1, ls="--")
        for pol in ("df30i", "df300", "s3fifo", "slru75"):
            label, color, marker, ls = STYLE[pol]
            pts = sorted(d[(tr, pol)].items())
            ax.plot([b * 512 / 1e6 for b, _ in pts], [(h - lru[b]) * 100 for b, h in pts], color=color,
                    lw=2, marker=marker, ms=4, label=label)
        ax.set_xscale("log")
        ax.set_title(tr, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("cache size (M tokens, log scale)", color=INK2, fontsize=8)
        style_axes(ax)
    axes[0].set_ylabel("hit rate minus LRU (points)", color=INK2, fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "vs_lru.png"), dpi=200)


def fig_half_life(d, out, sizes=(2000, 4000, 8000, 16000, 32000)):
    ramp = ["#9dc8f7", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]  # sequential blue: bigger cache = darker
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, tr in zip(axes, TRACES):
        hls = sorted(int(re.match(r"df(\d+)", p).group(1)) for (t, p) in d if t == tr and p.startswith("df"))
        ax.axhline(0, color=INK2, lw=1, ls="--")
        for b, color in zip(sizes, ramp):
            lru, bel = d[(tr, "lru")][b], d[(tr, "belady")][b]
            gap = bel - lru
            ys = []
            for hl in hls:
                pol = f"df{hl}" + ("i" if hl == 30 else "")
                ys.append((d[(tr, pol)][b] - lru) / gap * 100 if gap > 1e-9 else 0)
            ax.plot(hls, ys, color=color, lw=2, marker="o", ms=4, label=f"{b * 512 / 1e6:.1f} M tokens")
        ax.set_ylim(-60, 40)
        ax.axvline(30, color=INK2, lw=0.8, ls=":")
        ax.text(31, -58, " ours: 30 s", color=INK2, fontsize=7, va="bottom")
        ax.set_xscale("log")
        ax.set_title(tr, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("half-life (s, log scale)", color=INK2, fontsize=8)
        style_axes(ax)
    axes[0].set_ylabel("LRU-to-Belady gap closed (%)", color=INK2, fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK, title="cache size", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "half_life.png"), dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default="results/figures/realtrace")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.csv)
    fig_hit_rate(d, a.out)
    fig_vs_lru(d, a.out)
    fig_half_life(d, a.out)


if __name__ == "__main__":
    main()
