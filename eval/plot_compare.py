"""Figure for a side-by-side policy comparison (Phase 6.6; reused in Phase 7).

    python eval/plot_compare.py results/tables/phase6/compare.json results/figures/phase6/compare.png

Left: token hit rate per scenario and policy. Right: goodput change against LRU at the same
operating point. Colours follow the Phase 5 figures (LRU grey as the reference).
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"lru": "#8C8C8C", "slru75": "#E69F00", "s3fifo": "#009E73", "df30qi": "#0072B2"}
LABELS = {"lru": "LRU", "slru75": "segmented LRU 75%", "s3fifo": "S3-FIFO", "df30qi": "ours"}
SCEN = {"stable_r14": "stable\n14 req/s", "drift_r14": "drift\n14 req/s",
        "oneoff30_r10": "30% one-off\n10 req/s", "oneoff30_r12": "30% one-off\n12 req/s",
        "b800_stable_r8": "800 blocks\nstable, 8 req/s"}
ORDER = list(SCEN)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(colors="#555555", labelsize=8.5)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.set_axisbelow(True)


def main(src, dst):
    rows = json.load(open(src))
    data = {(r["scenario"], r["policy"]): r for r in rows}
    scens = [s for s in ORDER if (s, "lru") in data] + \
        sorted({r["scenario"] for r in rows} - set(ORDER))
    pols = [p for p in COLORS if any((s, p) in data for s in scens)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    w = 0.8 / len(pols)
    for i, p in enumerate(pols):
        xs = [k + (i - (len(pols) - 1) / 2) * w for k in range(len(scens))]
        ys = [100 * data[(s, p)]["hit"] if (s, p) in data else 0 for s in scens]
        a1.bar(xs, ys, width=w * 0.9, color=COLORS[p], label=LABELS[p], edgecolor="white", linewidth=0.6)
        if p == "df30qi":
            for x, y in zip(xs, ys):
                a1.text(x, y + 0.8, f"{y:.0f}", ha="center", va="bottom", fontsize=7.5, color="#333333")
    a1.set_xticks(range(len(scens)), [SCEN.get(s, s) for s in scens])
    a1.set_ylabel("token hit rate (%)", color="#333333")
    a1.set_ylim(0, 75)
    a1.set_title("Hit rate at the same operating point", fontsize=10, color="#191919", loc="left")
    style(a1)

    others = [p for p in pols if p != "lru"]
    w2 = 0.8 / len(others)
    for i, p in enumerate(others):
        xs = [k + (i - (len(others) - 1) / 2) * w2 for k in range(len(scens))]
        ys = [100 * (data[(s, p)]["goodput"] / data[(s, "lru")]["goodput"] - 1)
              if (s, p) in data and (s, "lru") in data else 0 for s in scens]
        a2.bar(xs, ys, width=w2 * 0.9, color=COLORS[p], label=LABELS[p], edgecolor="white", linewidth=0.6)
        if p == "df30qi":
            for x, y in zip(xs, ys):
                a2.text(x, y + (0.4 if y >= 0 else -0.4), f"{y:+.1f}", ha="center",
                        va="bottom" if y >= 0 else "top", fontsize=7.5, color="#333333")
    lo, hi = a2.get_ylim()
    a2.set_ylim(lo, hi + 0.12 * (hi - lo))
    a2.axhline(0, color="#8C8C8C", linewidth=1)
    a2.set_xticks(range(len(scens)), [SCEN.get(s, s) for s in scens])
    a2.set_ylabel("goodput vs LRU (%)", color="#333333")
    a2.set_title("Goodput change against LRU (requests/s meeting the SLO)", fontsize=10,
                 color="#191919", loc="left")
    style(a2)
    h, lab = a1.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(pols), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    fig.savefig(dst, dpi=160)
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
