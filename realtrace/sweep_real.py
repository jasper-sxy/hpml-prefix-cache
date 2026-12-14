"""Replay the Mooncake traces in the simulator: policies x cache sizes.

    python realtrace/sweep_real.py realtrace/data/*_trace.jsonl --out results/tables/realtrace/sweep

Writes <out>.csv (one row per trace x cache size x policy) and <out>.txt (token hit rate
tables, and per policy the share of the LRU-to-Belady gap it closes:
(policy - LRU) / (Belady - LRU), as in sim/sweep.py).

Cache sizes are in 512-token blocks (1,000 blocks = 0.51 M tokens; our GPU runs used
1,600 x 16 = 25.6 k tokens, far below a single long Mooncake prompt). The smallest size, 2,000
blocks, is the smallest without overflow: below it, the blocks pinned by running requests
alone exceed the cache (at 1,000 they do).
"""
import argparse
import csv
import itertools
import multiprocessing
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import mooncake_sim as ms  # noqa: E402
import policies  # noqa: E402
from simulate import Simulator  # noqa: E402

POLICIES = "lru,belady,slru75,s3fifo,lfu,df10,df30i,df60,df120,df300,df600,df1800"
SIZES = "2000,3000,4000,6000,8000,12000,16000,24000,32000,64000"
_cache = {}


def job(args):
    path, blocks, pol = args
    if path not in _cache:
        _cache[path] = ms.build(ms.load_trace(path))
    lives, actions, times = _cache[path]
    s = Simulator(blocks, policies.make(pol, lives=lives, actions=actions), block_size=ms.BLOCK).run(lives, actions, times)
    return {"trace": os.path.basename(path).replace("_trace.jsonl", ""), "blocks": blocks,
            "Mtokens": round(blocks * ms.BLOCK / 1e6, 2), "policy": pol,
            "hit_rate": s["token_hit_rate"], "evictions": s["evictions"],
            "overflow_blocks": s["overflow_blocks"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("traces", nargs="+")
    p.add_argument("--policies", default=POLICIES)
    p.add_argument("--sizes", default=SIZES)
    p.add_argument("--out", default="results/tables/realtrace/sweep")
    p.add_argument("--procs", type=int, default=os.cpu_count())
    a = p.parse_args()
    pols = a.policies.split(",")
    sizes = [int(x) for x in a.sizes.split(",")]
    jobs = list(itertools.product(a.traces, sizes, pols))
    with multiprocessing.Pool(a.procs) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hr = {(r["trace"], r["blocks"], r["policy"]): r["hit_rate"] for r in rows}
    lines = []
    for tr in dict.fromkeys(r["trace"] for r in rows):
        lines.append(f"\n== {tr}: token hit rate (rows: cache size in 512-token blocks / M tokens)")
        lines.append(f"{'blocks':>8s}{'Mtok':>7s}" + "".join(f"{q:>9s}" for q in pols))
        for b in sizes:
            lines.append(f"{b:>8d}{b * ms.BLOCK / 1e6:>7.2f}" + "".join(f"{hr[(tr, b, q)]:>9.4f}" for q in pols))
        lines.append(f"-- {tr}: share of the LRU-to-Belady gap closed (negative = worse than LRU)")
        lines.append(f"{'blocks':>8s}{'':>7s}" + "".join(f"{q:>9s}" for q in pols if q not in ('lru', 'belady')))
        for b in sizes:
            lru, bel = hr[(tr, b, "lru")], hr[(tr, b, "belady")]
            gap = bel - lru
            cells = "".join(
                f"{((hr[(tr, b, q)] - lru) / gap if gap > 1e-9 else 0):>9.2f}" for q in pols if q not in ("lru", "belady"))
            lines.append(f"{b:>8d}{'':>7s}" + cells)
    over = [r for r in rows if r["overflow_blocks"]]
    lines.append(f"\nruns with overflow (blocks in use exceeded the cache): {len(over)}")
    text = "\n".join(lines)
    print(text)
    with open(a.out + ".txt", "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
