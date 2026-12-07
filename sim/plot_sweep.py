"""Phase 5.3 figures from sim/sweep.py's CSV.

    python sim/plot_sweep.py results/tables/phase5/sweep.csv --out results/figures/phase5

1. sim_hit_rate_by_scenario.png: token hit rate of LRU, segmented LRU (75%),
   decayed frequency (30 s half-life) per scenario, with Belady's ceiling as
   a black tick above each group.
3. sim_lookahead.png (when the CSV is a lookahead sweep, policies df30laH):
   share of the gap closed vs. how far ahead admissions are known.
2. sim_half_life.png: share of the LRU-to-Belady gap closed by decayed
   frequency as a function of the half-life (mean and worst scenario), with
   segmented LRU and S3-FIFO as reference lines.
"""
import argparse
import csv
import math
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colours (colour-blind safe), one per policy, fixed order
COLORS = {"lru": "#8C8C8C", "slru75": "#E69F00", "df30": "#0072B2"}
LABELS = {"lru": "LRU (vLLM default)", "slru75": "Segmented LRU, 75% protected",
          "df30": "Decayed frequency, 30 s half-life"}
NICE = {
    "stable_r12": "stable", "drift_r12": "drift once", "driftevery60_r12": "drift every 60 s",
    "burst_r10": "burst", "oneoff30_r8": "30% one-off", "driftoneoff30_r8": "drift + one-off",
    "stable_a0.6_r10": "stable, α 0.6", "oneoff30_a0.6_r8": "one-off, α 0.6",
    "stable_a1.2_r18": "stable, α 1.2", "oneoff30_a1.2_r10": "one-off, α 1.2",
    "b800_stable_r6": "stable, 800 blk", "b800_oneoff30_r4": "one-off, 800 blk",
}
ORDER = ["stable_r12", "drift_r12", "driftevery60_r12", "burst_r10", "oneoff30_r8",
         "driftoneoff30_r8", "stable_a0.6_r10", "oneoff30_a0.6_r8", "stable_a1.2_r18",
         "oneoff30_a1.2_r10", "b800_stable_r6", "b800_oneoff30_r4"]


def load(path):
    hit, gap = defaultdict(dict), defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            hit[r["policy"]][r["scenario"]] = 100 * float(r["hit_rate"])
            gap[r["policy"]][r["scenario"]] = float(r["gap_closed"])
    return hit, gap


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(colors="#555555", labelsize=9)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_scenarios(hit, out):
    scens = [s for s in ORDER if s in hit["lru"]] + sorted(set(hit["lru"]) - set(ORDER))
    pols = [p for p in ("lru", "slru75", "df30") if p in hit]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    w = 0.26
    for i, p in enumerate(pols):
        xs = [k + (i - (len(pols) - 1) / 2) * w for k in range(len(scens))]
        ax.bar(xs, [hit[p][s] for s in scens], width=w * 0.92, color=COLORS[p],
               label=LABELS[p], edgecolor="white", linewidth=0.6)
    for k, s in enumerate(scens):
        y = hit["belady"][s]
        ax.plot([k - 1.6 * w, k + 1.6 * w], [y, y], color="black", linewidth=1.6,
                label="Belady (offline ceiling)" if k == 0 else None)
        if "df30" in hit:  # gain over LRU, written above the group's ceiling tick
            d = hit["df30"][s] - hit["lru"][s]
            top = max(y, max(hit[p][s] for p in pols))
            ax.text(k, top + 1.2, f"+{d:.1f}", ha="center", va="bottom", fontsize=8.5,
                    color="#0072B2")
    ax.set_xticks(range(len(scens)))
    ax.set_xticklabels([NICE.get(s, s) for s in scens], rotation=30, ha="right")
    ax.set_ylabel("token hit rate (%)", color="#333333")
    ax.set_ylim(0, 100)
    style(ax)
    ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0, 1.09))
    ax.set_title("Simulated prefix-cache hit rate per scenario "
                 "(blue numbers: decayed frequency minus LRU, in points)", loc="left", fontsize=11, pad=30)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sim_hit_rate_by_scenario.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_half_life(gap, out):
    pts = []
    for p in gap:
        m = re.fullmatch(r"df(\d+(?:\.\d+)?)", p)
        if m:
            pts.append((float(m.group(1)), p))
    if "lfu" in gap:
        pts.append((math.inf, "lfu"))
    pts.sort()
    if not pts:
        return
    xs = list(range(len(pts)))
    mean = [sum(gap[p].values()) / len(gap[p]) for _, p in pts]
    worst = [min(gap[p].values()) for _, p in pts]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, mean, color="#0072B2", linewidth=2, marker="o", markersize=8, label="mean over scenarios")
    ax.plot(xs, worst, color="#0072B2", linewidth=2, marker="o", markersize=8, linestyle="--",
            markerfacecolor="white", label="worst scenario")
    for name, color in (("slru75", "#E69F00"), ("s3fifo", "#009E73")):
        if name in gap:
            v = sum(gap[name].values()) / len(gap[name])
            ax.plot([xs[0] - 0.3, xs[-1] + 0.25], [v, v], color=color, linewidth=1.4, linestyle=":")
            ax.text(xs[-1] + 0.35, v, {"slru75": "segmented LRU 75% (mean)",
                                      "s3fifo": "S3-FIFO (mean)"}[name],
                    va="center", fontsize=8.5, color=color)
    ax.set_xlim(-0.4, len(xs) + 1.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(["no decay\n(LFU)" if h == math.inf else f"{h:g} s" for h, _ in pts])
    ax.set_xlabel("half-life of the decayed frequency", color="#333333")
    ax.set_ylabel("share of LRU-to-Belady gap closed", color="#333333")
    ax.set_ylim(0, 0.7)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower center")
    ax.set_title("Decayed frequency: half-life sensitivity (12 logs)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sim_half_life.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_lookahead(gap, hit, out):
    """Share of the LRU-to-Belady gap closed vs. how far ahead the policy sees."""
    pts = []
    for p in gap:
        m = re.fullmatch(r"df30la(\d+(?:\.\d+)?)", p)
        if m:
            pts.append((float(m.group(1)), p))
    if not pts:
        return
    pts.sort()
    hs = [0.0] + [h for h, _ in pts]
    names = ["df30"] + [p for _, p in pts]
    mean = [sum(gap[p].values()) / len(gap[p]) for p in names]
    worst = [min(gap[p].values()) for p in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xs = list(range(len(hs)))
    ax.plot(xs, mean, color="#0072B2", linewidth=2, marker="o", markersize=8, label="mean over scenarios")
    ax.plot(xs, worst, color="#0072B2", linewidth=2, marker="o", markersize=8, linestyle="--",
            markerfacecolor="white", label="worst scenario")
    refs = [("oracle_pop", "#CC79A7", "perfect popularity, no timing (oracle)"),
            ("df30q", "#009E73", "real waiting queue (seen 10-50 ms ahead)")]
    for name, color, label in refs:
        if name in gap:
            v = sum(gap[name].values()) / len(gap[name])
            ax.plot([xs[0] - 0.3, xs[-1] + 0.25], [v, v], color=color, linewidth=1.4, linestyle=":")
            ax.text(xs[-1] + 0.35, v, label, va="center", fontsize=8.5, color=color)
    ax.set_xlim(-0.4, len(xs) + 2.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(["none" if h == 0 else f"{h:g} s" for h in hs])
    ax.set_xlabel("how far ahead admissions are known (decayed frequency, 30 s half-life)",
                  color="#333333")
    ax.set_ylabel("share of LRU-to-Belady gap closed", color="#333333")
    ax.set_ylim(0, 1.0)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Value of knowing requests in advance (12 logs)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sim_lookahead.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default="results/figures/phase5")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    hit, gap = load(a.csv)
    if any(p.startswith("df30la") for p in gap):  # a lookahead sweep
        plot_lookahead(gap, hit, a.out)
        print("wrote", os.path.join(a.out, "sim_lookahead.png"))
        return
    plot_scenarios(hit, a.out)
    plot_half_life(gap, a.out)
    print("wrote", os.path.join(a.out, "sim_hit_rate_by_scenario.png"), "and sim_half_life.png")


if __name__ == "__main__":
    main()
