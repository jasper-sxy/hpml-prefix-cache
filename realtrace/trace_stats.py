"""Statistics of the Mooncake traces: size, lengths, arrival rate and how much prefix reuse they
contain, compared with our synthetic traces.

    python realtrace/trace_stats.py realtrace/data/*.jsonl --out results/tables/realtrace/trace_stats.md

Reuse is measured at the trace's own granularity (512-token blocks):
  - unique blocks: distinct hash ids; x 512 tokens = the cache needed to keep everything;
  - infinite-cache hit rate: share of prompt tokens a cache that never evicts could serve,
    following the same rule as vLLM (a prefix lookup stops at the first miss, and the last
    prompt token is always computed); this is the ceiling for every policy;
  - reuse distance: for each hit block, the number of distinct blocks requested since the
    previous use of the same block (the LRU cache size, in blocks, that would just catch it).
"""
import argparse
import json
import os
import statistics

BLOCK = 512


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def full_chain(r):
    """Hash ids of the full 512-token prompt blocks (the last, partial block is never cached)."""
    return r["hash_ids"][: r["input_length"] // BLOCK]


def stats(reqs):
    reqs = sorted(reqs, key=lambda r: r["timestamp"])
    seen = set()
    hit_tokens = q_tokens = 0
    for r in reqs:
        chain = full_chain(r)
        kmax = min(len(chain), (r["input_length"] - 1) // BLOCK)
        k = 0
        while k < kmax and chain[k] in seen:
            k += 1
        hit_tokens += k * BLOCK
        q_tokens += r["input_length"]
        seen.update(chain)
    # reuse distance in distinct blocks (one pass with a last-use index; exact but O(n log n) via sorted list)
    last = {}
    order = []  # access sequence of hashes
    for r in reqs:
        order.extend(full_chain(r))
    import bisect
    marks = []  # sorted positions that are the latest access of some hash
    dists = []
    for i, h in enumerate(order):
        if h in last:
            j = last[h]
            dists.append(len(marks) - bisect.bisect_right(marks, j))
            marks.pop(bisect.bisect_left(marks, j))
        last[h] = i
        marks.append(i)
    dur = (reqs[-1]["timestamp"] - reqs[0]["timestamp"]) / 1000
    inl = [r["input_length"] for r in reqs]
    outl = [r["output_length"] for r in reqs]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    return {
        "requests": len(reqs),
        "duration_s": round(dur, 1),
        "rate_req_s": round(len(reqs) / dur, 2) if dur else None,
        "input_mean": round(statistics.mean(inl)),
        "input_p50": q(inl, 0.5),
        "input_p99": q(inl, 0.99),
        "output_mean": round(statistics.mean(outl)),
        "unique_blocks": len(seen),
        "footprint_Mtokens": round(len(seen) * BLOCK / 1e6, 2),
        "inf_cache_hit_rate": round(hit_tokens / q_tokens, 4),
        "reuse_dist_p50_blocks": q(dists, 0.5) if dists else None,
        "reuse_dist_p90_blocks": q(dists, 0.9) if dists else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("traces", nargs="+")
    p.add_argument("--out", help="write a markdown table here")
    a = p.parse_args()
    rows = []
    for path in a.traces:
        s = stats(load(path))
        s["trace"] = os.path.basename(path).replace("_trace.jsonl", "")
        rows.append(s)
        print(json.dumps(s))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        cols = ["trace"] + [k for k in rows[0] if k != "trace"]
        with open(a.out, "w") as f:
            f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
            for r in rows:
                f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")


if __name__ == "__main__":
    main()
