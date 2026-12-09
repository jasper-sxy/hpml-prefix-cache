"""Phase 6.4b: output agreement with the reference, split by how much of the prompt hit.

Same matching as compare_outputs.py (by document, question and prefix length), but each
request goes into one of four groups by its prefix-cache hit (cached_tokens):

    miss        nothing reused
    part doc    part of the 1024-token document reused (the chain was cut earlier)
    full doc    exactly the document reused
    doc + q     the document and part of the question reused (same question seen before)

For each run and group: the share of requests in the group and the share whose 64 output
tokens are identical to the reference. If a policy's lower agreement comes from one group
(e.g. more partial hits), it shows here.

    python eval/agreement_by_hit.py --ref results/raw/phase3_correctness/ref_off_seq_a_* \
        results/raw/phase6_df results/raw/phase6_baselines
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_outputs import first_diff, key, load  # noqa: E402

GROUPS = ["miss", "part doc", "full doc", "doc + q"]


def group(r):
    c = r.get("cached_tokens") or 0
    p = r["prefix_len"]
    if c == 0:
        return "miss"
    if c < p:
        return "part doc"
    if c == p:
        return "full doc"
    return "doc + q"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    ref_dir = sorted(glob.glob(a.ref))[0]
    ref = {key(r): r["output_ids"] for r in load(ref_dir)}
    runs = []
    for path in a.paths:
        if os.path.exists(os.path.join(path, "requests.jsonl")):
            runs.append(path)
        else:
            runs += sorted(os.path.dirname(x) for x in glob.glob(os.path.join(path, "*", "requests.jsonl")))
    hdr = f"{'run':<34}{'all':>7}"
    for g in GROUPS:
        hdr += f"{g + ' n%':>12}{'same%':>7}"
    print(hdr)
    for d in runs:
        if os.path.samefile(d, ref_dir):
            continue
        rows = [(group(r), first_diff(r["output_ids"], ref[key(r)]) is None)
                for r in load(d) if key(r) in ref]
        if not rows:
            continue
        n = len(rows)
        line = f"{os.path.basename(d)[:33]:<34}{100 * sum(s for _, s in rows) / n:>6.1f}%"
        for g in GROUPS:
            sel = [s for gg, s in rows if gg == g]
            line += f"{100 * len(sel) / n:>11.1f}%"
            line += f"{100 * sum(sel) / len(sel):>6.1f}%" if sel else f"{'-':>7}"
        print(line)
    print("n% = share of the run's requests in the group; same% = identical 64 tokens to the reference")


if __name__ == "__main__":
    main()
