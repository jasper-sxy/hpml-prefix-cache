"""Phase 5.3: run many policies over many event logs and compare them.

    python sim/sweep.py results/raw/phase4_eventlog_b1600/*_log_* results/raw/phase5_eventlog_more/*_log_* \
        --out results/tables/phase5/sweep

Each log is replayed at its own block budget (from experiment.json). For every
policy and scenario the script reports the token hit rate and the share of the
LRU-to-Belady gap it closes:

    gap closed = (policy - LRU) / (Belady - LRU)

and, per policy, the mean and the worst gap closed over all scenarios, and its
worst change against LRU in points. A policy we keep must not be worse than
LRU anywhere, so the worst column matters as much as the mean.

Writes <out>.csv (one row per policy x scenario) and <out>.txt (the tables).
Logs are replayed in parallel, one process per log.
"""
import argparse
import csv
import glob
import json
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align as alignmod  # noqa: E402
import logtrace  # noqa: E402
import policies  # noqa: E402
from simulate import Simulator, run_blocks  # noqa: E402

DEFAULT = ("lru,belady,slru25,slru50,slru75,slru90,s3fifo,lfu,"
           "df5,df10,df20,df30,df60,df120")


def scenario_name(run_dir):
    try:
        with open(os.path.join(run_dir, "experiment.json")) as f:
            label = json.load(f)["label"]
    except (OSError, KeyError, ValueError):
        label = os.path.basename(os.path.normpath(run_dir))
    return label.removesuffix("_log").replace("_lru", "")


def replay(job):
    run_dir, names = job
    lives, actions, _, times = logtrace.load(os.path.join(run_dir, "kv_events.tsv"), with_times=True)
    blocks = run_blocks(run_dir)
    ctx = None
    if any(policies.needs_align(n, actions) for n in names):
        ctx = alignmod.align(run_dir, lives, actions, times)
    out = {}
    for n in names:
        pol = policies.make(n, lives=lives, actions=actions, ctx=ctx)
        s = Simulator(blocks, pol).run(lives, actions, times)
        out[n] = {"hit_rate": s["token_hit_rate"], "overflow": s["overflow_blocks"]}
    return scenario_name(run_dir), blocks, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--policies", default=DEFAULT)
    p.add_argument("--out", default="results/tables/phase5/sweep")
    p.add_argument("--procs", type=int, default=12)
    a = p.parse_args()
    names = ["lru", "belady"] + [n for n in a.policies.split(",") if n not in ("lru", "belady")]
    for n in names:  # fail early on an unknown name
        if not policies.needs_align(n):
            policies.make(n, lives=[], actions=[])
    dirs = [d for g in a.run_dirs for d in sorted(glob.glob(g))
            if os.path.exists(os.path.join(d, "kv_events.tsv"))]
    if not dirs:
        sys.exit("no run directories with kv_events.tsv")
    with multiprocessing.Pool(min(a.procs, len(dirs))) as pool:
        results = pool.map(replay, [(d, names) for d in dirs])
    results.sort(key=lambda r: (r[1] != 1600, r[0]))  # 1600-block scenarios first

    rows, gap = [], {}
    for scen, blocks, res in results:
        lru, bel = res["lru"]["hit_rate"], res["belady"]["hit_rate"]
        for n in names:
            h = res[n]["hit_rate"]
            g = (h - lru) / (bel - lru) if bel > lru else 0.0
            gap.setdefault(n, {})[scen] = g
            rows.append({"policy": n, "scenario": scen, "blocks": blocks, "hit_rate": h,
                         "gap_closed": round(g, 4), "vs_lru_points": round(100 * (h - lru), 2),
                         "overflow": res[n]["overflow"]})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    scens = [r[0] for r in results]
    hit = {(r["policy"], r["scenario"]): r["hit_rate"] for r in rows}
    width = max(9, max(len(s) for s in scens) + 1)
    lines = []
    lines.append("Token hit rate (%)  [scenario columns; budget 800 marked by b800]")
    lines.append(f"{'policy':10s}" + "".join(f"{s:>{width}s}" for s in scens))
    for n in names:
        lines.append(f"{n:10s}" + "".join(f"{100 * hit[(n, s)]:>{width}.1f}" for s in scens))
    lines.append("")
    lines.append("Share of the LRU-to-Belady gap closed, and worst change against LRU")
    lines.append(f"{'policy':10s}{'mean':>8s}{'worst':>8s}{'worst vs LRU':>14s}  worst scenario")
    summary = []
    for n in names:
        if n in ("lru", "belady"):
            continue
        g = gap[n]
        worst = min(g, key=g.get)
        dlru = min(100 * (hit[(n, s)] - hit[("lru", s)]) for s in scens)
        summary.append((sum(g.values()) / len(g), g[worst], dlru, worst, n))
    for mean, worst_g, dlru, worst, n in sorted(summary, reverse=True):
        lines.append(f"{n:10s}{mean:>8.2f}{worst_g:>8.2f}{dlru:>+13.1f}p  {worst}")
    overflow = [r for r in rows if r["overflow"]]
    if overflow:
        lines.append("")
        lines.append(f"WARNING: {len(overflow)} replays needed blocks beyond the budget: "
                     + ", ".join(f"{r['policy']}@{r['scenario']}" for r in overflow[:8]))
    text = "\n".join(lines)
    with open(a.out + ".txt", "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
