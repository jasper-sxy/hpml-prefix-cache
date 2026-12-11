"""Phase 7 tables and figures from the held-out runs (labels <scenario>_r<rate>_s<seed>_<policy>).

    python eval/phase7_report.py results/raw/phase7_a results/raw/phase7_b ... \
        --tables results/tables/phase7 --figures results/figures/phase7

Writes:
  per_rate.md      goodput, SLO attainment, hit rate, TTFT p99 per scenario x rate x policy
                   (mean +- std over the 3 trace seeds)
  main_table.md    Table 3: peak goodput per scenario and policy (per seed: best rate; then mean
                   +- std over seeds), change against LRU (paired per seed), mean hit rate
  extra.md         drift guardrail, caching off, GPU ablation of our method
  phase7.json      everything above, machine-readable
  goodput_vs_rate.png, ttft_p99_vs_rate.png   Figures 3 and 4
Seeds pair the policies: the change against LRU is computed seed by seed, then averaged.
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

LABEL = re.compile(r"^(?P<scen>.+?)_r(?P<rate>\d+(?:\.\d+)?)_s(?P<seed>\d+)_(?P<pol>.+)$")
POL_ORDER = ["off", "lru", "slru75", "s3fifo", "ours", "ours_noqueue", "ours_lfu"]
POL_NAME = {"off": "caching off", "lru": "LRU", "slru75": "segmented LRU 75%", "s3fifo": "S3-FIFO",
            "ours": "ours", "ours_noqueue": "ours without queue protection",
            "ours_lfu": "ours with LFU (no decay)"}
SCEN_NAME = {"stable": "stable, 1600 blocks", "oneoff30": "30% one-off, 1600 blocks",
             "b800_stable": "stable, 800 blocks", "b800_oneoff30": "30% one-off, 800 blocks",
             "drift": "drift once (150 s), 1600 blocks",
             "drift60": "drift every 60 s, 1600 blocks", "off": "caching off, 1600 blocks",
             "b800_off": "caching off, 800 blocks"}
MAIN = ["stable", "oneoff30", "b800_stable", "b800_oneoff30"]
COLORS = {"lru": "#8C8C8C", "slru75": "#E69F00", "s3fifo": "#009E73", "ours": "#0072B2", "off": "#CC79A7"}


def load(paths):
    runs = {}
    for p in paths:
        for f in sorted(glob.glob(os.path.join(p, "*", "summary.json"))):
            d = os.path.dirname(f)
            label = json.load(open(os.path.join(d, "experiment.json")))["label"]
            m = LABEL.match(label)
            if not m:
                continue
            s = json.load(open(f))
            runs[label] = {  # latest run per label wins (directories sort by time)
                "scen": m["scen"], "rate": float(m["rate"]), "seed": int(m["seed"]), "pol": m["pol"],
                "goodput": s["goodput_req_s"], "slo": s["slo_attainment"],
                "hit": s.get("token_hit_rate_server"), "ttft_p99": s["ttft_ms"]["p99"],
                "ttft_p50": s["ttft_ms"]["p50"], "tpot_p50": s["tpot_ms"]["p50"], "dir": d}
    return list(runs.values())


def ms(v, fmt="{:.2f}"):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    if len(v) == 1:
        return fmt.format(v[0])
    return f"{fmt.format(st.mean(v))} ± {fmt.replace('+', '').format(st.stdev(v))}"


def pols_in(rows):
    have = {r["pol"] for r in rows}
    return [p for p in POL_ORDER if p in have] + sorted(have - set(POL_ORDER))


def per_rate(runs, out):
    lines = ["# Phase 7: every operating point (mean ± std over trace seeds)", ""]
    for scen in [s for s in MAIN + ["drift", "drift60"] if any(r["scen"] == s for r in runs)]:
        rows = [r for r in runs if r["scen"] == scen]
        pols = pols_in(rows)
        lines += [f"## {SCEN_NAME.get(scen, scen)}", "",
                  "| rate | metric | " + " | ".join(POL_NAME.get(p, p) for p in pols) + " |",
                  "|---|---|" + "---|" * len(pols)]
        for rate in sorted({r["rate"] for r in rows}):
            for key, name, fmt in (("goodput", "goodput (req/s)", "{:.2f}"), ("slo", "SLO met", "{:.3f}"),
                                   ("hit", "token hit rate", "{:.3f}"), ("ttft_p99", "TTFT p99 (ms)", "{:.0f}")):
                cells = [ms([r[key] for r in rows if r["rate"] == rate and r["pol"] == p], fmt) for p in pols]
                lines.append(f"| {rate:g} | {name} | " + " | ".join(cells) + " |")
        lines.append("")
    open(os.path.join(out, "per_rate.md"), "w").write("\n".join(lines))


def peak_table(runs, out):
    res = {}
    lines = ["# Table 3: peak goodput on held-out traces", "",
             "Per seed, the best goodput over the swept rates; mean ± std over the 3 seeds. "
             "Change against LRU is computed per seed, then averaged. Hit rate: mean over all "
             "rates and seeds.", "",
             "| scenario | " + " | ".join(POL_NAME[p] for p in ["lru", "slru75", "s3fifo", "ours"]) + " |",
             "|---|---|---|---|---|"]
    for scen in [s for s in MAIN if any(r["scen"] == s for r in runs)]:
        rows = [r for r in runs if r["scen"] == scen]
        seeds = sorted({r["seed"] for r in rows})
        peak = defaultdict(dict)  # pol -> seed -> (goodput, rate)
        for p in {r["pol"] for r in rows}:
            for sd in seeds:
                pts = [r for r in rows if r["pol"] == p and r["seed"] == sd]
                if pts:
                    best = max(pts, key=lambda r: r["goodput"])
                    peak[p][sd] = (best["goodput"], best["rate"])
        cells = []
        res[scen] = {}
        for p in ["lru", "slru75", "s3fifo", "ours"]:
            if p not in peak:
                cells.append("-")
                continue
            g = [peak[p][sd][0] for sd in seeds if sd in peak[p]]
            hit = [r["hit"] for r in rows if r["pol"] == p and r["hit"] is not None]
            cell = f"{ms(g)}"
            ch = []
            if p != "lru" and "lru" in peak:
                ch = [100 * (peak[p][sd][0] / peak["lru"][sd][0] - 1) for sd in seeds
                      if sd in peak[p] and sd in peak["lru"]]
                cell += f" ({ms(ch, '{:+.1f}')}%, ahead on {sum(c > 0 for c in ch)}/{len(ch)} traces)"
            cell += f"; hit {st.mean(hit):.3f}" if hit else ""
            cells.append(cell)
            res[scen][p] = {"peak_mean": st.mean(g), "peak_std": st.stdev(g) if len(g) > 1 else 0.0,
                            "peak_rates": [peak[p][sd][1] for sd in seeds if sd in peak[p]],
                            "change_vs_lru_pct": ch, "hit_mean": st.mean(hit) if hit else None}
        lines.append(f"| {SCEN_NAME.get(scen, scen)} | " + " | ".join(cells) + " |")
    lines.append("")
    open(os.path.join(out, "main_table.md"), "w").write("\n".join(lines))
    return res


def extra(runs, out):
    lines = ["# Phase 7: guardrail, reference and ablation", ""]
    res = {}
    for title, scen_pred in (("Drift (popularity re-ranked once at 150 s, or every 60 s), 14 req/s, 1600 blocks",
                              lambda s: s in ("drift", "drift60")),
                             ("Caching off (stable traces)", lambda s: s in ("off", "b800_off"))):
        rows = [r for r in runs if scen_pred(r["scen"])]
        if not rows:
            continue
        lines += [f"## {title}", "", "| scenario | rate | policy | goodput | SLO met | TTFT p99 |", "|---|---|---|---|---|---|"]
        for (scen, rate, p) in sorted({(r["scen"], r["rate"], r["pol"]) for r in rows},
                                      key=lambda k: (k[0], k[1], POL_ORDER.index(k[2]) if k[2] in POL_ORDER else 99)):
            sel = [r for r in rows if (r["scen"], r["rate"], r["pol"]) == (scen, rate, p)]
            lines.append(f"| {SCEN_NAME.get(scen, scen)} | {rate:g} | {POL_NAME.get(p, p)} | "
                         f"{ms([r['goodput'] for r in sel])} | {ms([r['slo'] for r in sel], '{:.3f}')} | "
                         f"{ms([r['ttft_p99'] for r in sel], '{:.0f}')} |")
        lines.append("")
    abl = [r for r in runs if r["scen"].startswith("abl_")]
    if abl:
        lines += ["## GPU ablation of our method (same traces as the main runs)", "",
                  "| point | variant | goodput | change vs ours | token hit rate |", "|---|---|---|---|---|"]
        for scen, rate in sorted({(r["scen"][4:], r["rate"]) for r in abl}):
            for p in ["lru", "ours", "ours_noqueue", "ours_lfu"]:
                if p in ("lru", "ours"):
                    sel = [r for r in runs if r["scen"] == scen and r["rate"] == rate and r["pol"] == p]
                else:
                    sel = [r for r in abl if r["scen"] == "abl_" + scen and r["rate"] == rate and r["pol"] == p]
                if not sel:
                    continue
                ours = {r["seed"]: r for r in runs if r["scen"] == scen and r["rate"] == rate and r["pol"] == "ours"}
                ch = [100 * (r["goodput"] / ours[r["seed"]]["goodput"] - 1) for r in sel if r["seed"] in ours]
                lines.append(f"| {SCEN_NAME.get(scen, scen)}, {rate:g} req/s | {POL_NAME.get(p, p)} | "
                             f"{ms([r['goodput'] for r in sel])} | "
                             f"{'' if p == 'ours' else ms(ch, '{:+.1f}') + '%'} | "
                             f"{ms([r['hit'] for r in sel], '{:.3f}')} |")
        lines.append("")
    open(os.path.join(out, "extra.md"), "w").write("\n".join(lines))
    return res


def figures(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scens = [s for s in MAIN if any(r["scen"] == s for r in runs)]
    if not scens:
        return
    off = {1600: [r for r in runs if r["scen"] == "off"], 800: [r for r in runs if r["scen"] == "b800_off"]}
    for key, ylabel, fname in (("goodput", "goodput (requests/s meeting the SLO)", "goodput_vs_rate.png"),
                               ("ttft_p99", "TTFT p99 (ms)", "ttft_p99_vs_rate.png")):
        fig, axes = plt.subplots(1, len(scens), figsize=(3.4 * len(scens), 3.3), squeeze=False)
        for ax, scen in zip(axes[0], scens):
            rows = [r for r in runs if r["scen"] == scen]
            for p in ["lru", "slru75", "s3fifo", "ours"]:
                sel = [r for r in rows if r["pol"] == p]
                if not sel:
                    continue
                rates = sorted({r["rate"] for r in sel})
                mean = [st.mean([r[key] for r in sel if r["rate"] == x]) for x in rates]
                sd = [st.stdev(v) if len(v) > 1 else 0 for v in
                      ([r[key] for r in sel if r["rate"] == x] for x in rates)]
                ax.errorbar(rates, mean, yerr=sd, color=COLORS[p], marker="o", markersize=5,
                            linewidth=2 if p == "ours" else 1.4, capsize=2, label=POL_NAME[p])
            lo, hi = min(r["rate"] for r in rows), max(r["rate"] for r in rows)
            ax.set_xlim(lo - 0.4, hi + 0.4)
            ax.set_xticks(sorted({r["rate"] for r in rows}))
            if key == "goodput":
                ax.plot([lo - 0.4, hi + 0.4], [lo - 0.4, hi + 0.4], color="#CCCCCC", linewidth=0.8, zorder=0)
                # caching off ran on the stable traces: shown as its best mean goodput, stable panels only
                o = off[800 if scen.startswith("b800") else 1600]
                if o and "oneoff" not in scen:
                    best = max(st.mean([r["goodput"] for r in o if r["rate"] == x]) for x in {r["rate"] for r in o})
                    ax.axhline(best, color=COLORS["off"], linewidth=1.2, linestyle=":")
                    ax.text(lo - 0.3, best + 0.15, f"caching off, best: {best:.1f}", fontsize=7.5, color="#555555")
                ymin = min(min(r["goodput"] for r in rows), min([r["goodput"] for r in o] or [99]) if "oneoff" not in scen else 99)
                ax.set_ylim(max(0, ymin - 1), hi + 0.5)
            else:
                ax.axhline(300, color="#CCCCCC", linewidth=0.8, linestyle="--", zorder=0)
                ax.text(lo - 0.3, 315, "TTFT target", fontsize=7.5, color="#555555")
            ax.set_title(SCEN_NAME.get(scen, scen), fontsize=9.5, color="#191919", loc="left")
            ax.set_xlabel("offered load (requests/s)", fontsize=8.5, color="#333333")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=8, colors="#555555")
            ax.grid(color="#EEEEEE", linewidth=0.7)
        axes[0][0].set_ylabel(ylabel, fontsize=8.5, color="#333333")
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=8.5,
                   bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(os.path.join(out, fname), dpi=160)
        plt.close(fig)


def paired_figure(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = {(r["scen"], r["rate"], r["seed"], r["pol"]): r for r in runs}
    scens = [s for s in MAIN if any(r["scen"] == s for r in runs)]
    if not scens:
        return
    fig, axes = plt.subplots(1, len(scens), figsize=(3.4 * len(scens), 3.3), squeeze=False, sharey=True)
    for ax, scen in zip(axes[0], scens):
        rates = sorted({r["rate"] for r in runs if r["scen"] == scen})
        for p in [q for q in ["s3fifo", "slru75", "ours"] if any(r["pol"] == q and r["scen"] == scen for r in runs)]:
            m, sd = [], []
            for x in rates:
                ch = [100 * (g[(scen, x, k, p)]["goodput"] / g[(scen, x, k, "lru")]["goodput"] - 1)
                      for k in sorted({r["seed"] for r in runs}) if (scen, x, k, p) in g and (scen, x, k, "lru") in g]
                m.append(st.mean(ch))
                sd.append(st.stdev(ch) if len(ch) > 1 else 0)
            ax.errorbar(rates, m, yerr=sd, color=COLORS[p], marker="o", markersize=5,
                        linewidth=2 if p == "ours" else 1.4, capsize=2, label=POL_NAME[p])
        ax.axhline(0, color=COLORS["lru"], linewidth=1.2)
        ax.text(rates[-1] + 0.1, 0.3, "LRU", fontsize=8, color="#555555")
        ax.set_xlim(rates[0] - 0.4, rates[-1] + 0.6)
        ax.set_xticks(rates)
        ax.set_title(SCEN_NAME.get(scen, scen), fontsize=9.5, color="#191919", loc="left")
        ax.set_xlabel("offered load (requests/s)", fontsize=8.5, color="#333333")
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        ax.tick_params(labelsize=8, colors="#555555")
        ax.grid(color="#EEEEEE", linewidth=0.7)
    axes[0][0].set_ylabel("goodput change vs LRU, same trace (%)", fontsize=8.5, color="#333333")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, "goodput_change_vs_rate.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--tables", default="results/tables/phase7")
    ap.add_argument("--figures", default="results/figures/phase7")
    a = ap.parse_args()
    os.makedirs(a.tables, exist_ok=True)
    os.makedirs(a.figures, exist_ok=True)
    runs = load(a.paths)
    print(f"{len(runs)} runs")
    per_rate(runs, a.tables)
    peaks = peak_table(runs, a.tables)
    extra(runs, a.tables)
    figures(runs, a.figures)
    paired_figure(runs, a.figures)
    json.dump({"runs": runs, "peaks": peaks}, open(os.path.join(a.tables, "phase7.json"), "w"), indent=1)
    print(open(os.path.join(a.tables, "main_table.md")).read())


if __name__ == "__main__":
    main()
