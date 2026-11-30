"""Overhead of the event log: compare runs with the log on and off (Phase 4.3).

    python eventlog/compare_overhead.py results/raw/phase4_eventlog_b1600

Pairs run directories whose labels differ only in the _log / _nolog suffix and
prints goodput and latency side by side, with the relative change.
"""
import glob
import json
import os
import re
import sys


def load(run_dir):
    with open(os.path.join(run_dir, "summary.json")) as f:
        s = json.load(f)
    with open(os.path.join(run_dir, "experiment.json")) as f:
        label = json.load(f)["label"]
    return label, s


def main():
    exp_dir = sys.argv[1]
    runs = {}
    for d in sorted(glob.glob(os.path.join(exp_dir, "*", "summary.json"))):
        label, s = load(os.path.dirname(d))
        runs[label] = s  # the latest run of a label wins
    rows = [
        ("goodput req/s", lambda s: s["goodput_req_s"]),
        ("SLO attainment", lambda s: s["slo_attainment"]),
        ("TTFT p50 ms", lambda s: s["ttft_ms"]["p50"]),
        ("TTFT p99 ms", lambda s: s["ttft_ms"]["p99"]),
        ("TPOT p50 ms", lambda s: s["tpot_ms"]["p50"]),
        ("TPOT p99 ms", lambda s: s["tpot_ms"]["p99"]),
        ("token hit rate", lambda s: s["token_hit_rate_server"]),
    ]
    pairs = 0
    for label in sorted(runs):
        m = re.fullmatch(r"(.*)_log", label)
        if not m or f"{m.group(1)}_nolog" not in runs:
            continue
        on, off = runs[label], runs[f"{m.group(1)}_nolog"]
        pairs += 1
        print(f"\n=== {m.group(1)}")
        print(f"  {'':16s}{'log off':>10s}{'log on':>10s}{'change':>9s}")
        for name, get in rows:
            a, b = get(off), get(on)
            ch = f"{(b - a) / a * 100:+.1f}%" if a else "-"
            print(f"  {name:16s}{a:>10}{b:>10}{ch:>9s}")
    if not pairs:
        print("no *_log / *_nolog pairs with summary.json found in", exp_dir)


if __name__ == "__main__":
    main()
