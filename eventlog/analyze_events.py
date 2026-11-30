"""Check and summarize a block event log (Phase 4.3).

    python eventlog/analyze_events.py results/raw/phase4_eventlog_b1600/*_log_*

For each run directory with a kv_events.tsv this script

1. checks the log against vLLM's own counters:
   - prompt / hit tokens summed over Q events (non-preempted) must equal
     vllm:prefix_cache_queries / vllm:prefix_cache_hits in metrics_after.prom;
   - for every request, hit tokens in its Q events must equal 16 x its H events;
   - every evicted (E) block must carry the hash it was registered (C) with;
2. summarizes what LRU did, separately for prompt blocks and output blocks
   (blocks filled by generated tokens are cached too): how many cached blocks
   were evicted, how many of those had never been hit, how many came back
   (the same hash registered again after its last copy was evicted, i.e. the
   work was redone), and how long a freed block survives in the free queue.
   A hash registered while another block still holds it is a duplicate
   (two requests computed it at the same time), not a comeback.

Writes eventlog_summary.json next to the log and exits 1 if any check fails.
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np


def read_counter(path, name):
    total, found = 0.0, False
    with open(path) as f:
        for line in f:
            if line.startswith(name + "{") or line.startswith(name + " "):
                total += float(line.split()[-1])
                found = True
    return total if found else None


def frac(a, b):
    return round(a / b, 4) if b else None


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 3) if len(xs) else None


def analyze(run_dir, block_size):
    path = os.path.join(run_dir, "kv_events.tsv")
    q_tok = q_hit = q_pre = 0
    q_hits_by_req = collections.Counter()
    h_by_req = collections.Counter()
    counts = collections.Counter()
    h_free = h_shared = 0
    live = {}           # block id -> state of the cached content it holds
    copies = collections.Counter()  # hash -> number of blocks holding it now
    evicted_at = {}     # hash -> time its last copy was evicted
    prompt_blocks = {}  # request -> full prompt blocks at first admission
    e_unmatched = 0
    duplicates = 0
    kinds = ("prompt", "output")
    evict_n = dict.fromkeys(kinds, 0)
    evict_never_hit = dict.fromkeys(kinds, 0)
    comeback_gap = {k: [] for k in kinds}
    # last-copy evictions and later comebacks, split by "hit at least once before eviction"
    lost = {k: [0, 0] for k in kinds}
    back = {k: [0, 0] for k in kinds}
    evict_age, evict_idle, evict_pos = [], [], []
    t_end = 0.0

    with open(path) as f:
        rows = csv.reader((line for line in f if not line.startswith("#")), delimiter="\t")
        next(rows)  # header
        for t, ev, req, blk, pos, h, extra in rows:
            t = float(t)
            t_end = t
            counts[ev] += 1
            if ev == "Q":
                n, hit, pre = (int(x) for x in extra.split(","))
                prompt_blocks.setdefault(req, n // block_size)
                q_hits_by_req[req] += hit
                if pre:
                    q_pre += 1
                else:
                    q_tok += n
                    q_hit += hit
            elif ev == "H":
                h_by_req[req] += 1
                if extra == "free":
                    h_free += 1
                else:
                    h_shared += 1
                state = live.get(int(blk))
                if state is not None:
                    state["hits"] += 1
            elif ev == "C":
                # The first prompt blocks are registered before the request's Q event (at
                # allocation), so an unknown request means a prompt block.
                kind = "prompt" if int(pos) < prompt_blocks.get(req, 1 << 30) else "output"
                if copies[h] > 0:
                    duplicates += 1
                elif h in evicted_at:
                    t_e, k_e, was_hit = evicted_at.pop(h)
                    comeback_gap[kind].append(t - t_e)
                    back[k_e][was_hit] += 1
                copies[h] += 1
                live[int(blk)] = {"hash": h, "t_c": t, "t_f": None, "hits": 0, "kind": kind}
            elif ev == "F":
                state = live.get(int(blk))
                if state is not None:
                    state["t_f"] = t
            elif ev == "E":
                state = live.pop(int(blk), None)
                if state is None or state["hash"] != h:
                    e_unmatched += 1
                    continue
                copies[h] -= 1
                kind = state["kind"]
                if copies[h] == 0:  # the content is gone from the cache
                    was_hit = int(state["hits"] > 0)
                    evicted_at[h] = (t, kind, was_hit)
                    lost[kind][was_hit] += 1
                evict_n[kind] += 1
                evict_never_hit[kind] += state["hits"] == 0
                evict_age.append(t - state["t_c"])
                if state["t_f"] is not None:
                    evict_idle.append(t - state["t_f"])
                if kind == "prompt":
                    evict_pos.append(int(pos))
            elif ev == "R":
                live.clear()
                copies.clear()

    # 1. checks
    metrics = os.path.join(run_dir, "metrics_after.prom")
    m_q = read_counter(metrics, "vllm:prefix_cache_queries_total") if os.path.exists(metrics) else None
    m_h = read_counter(metrics, "vllm:prefix_cache_hits_total") if os.path.exists(metrics) else None
    reqs = set(q_hits_by_req) | set(h_by_req)
    bad_reqs = [r for r in reqs if q_hits_by_req[r] != block_size * h_by_req[r]]
    checks = {
        "queries_match_metrics": m_q is not None and int(m_q) == q_tok,
        "hits_match_metrics": m_h is not None and int(m_h) == q_hit,
        "per_request_hits_match": not bad_reqs,
        "evictions_match_registrations": e_unmatched == 0,
    }

    evict_pos = np.array(evict_pos)
    by_kind = {}
    for k in kinds:
        n_e = evict_n[k]
        gaps = comeback_gap[k]
        by_kind[k] = {
            "evictions": n_e,
            "never_hit_frac": round(evict_never_hit[k] / n_e, 4) if n_e else None,
            "recomputed": len(gaps),
            "recomputed_frac": round(len(gaps) / n_e, 4) if n_e else None,
            "recomputed_tokens": len(gaps) * block_size,
            "comeback_gap_s": {"p10": pct(gaps, 10), "p50": pct(gaps, 50), "p90": pct(gaps, 90)},
            "came_back_frac_if_never_hit": frac(back[k][0], lost[k][0]),
            "came_back_frac_if_hit": frac(back[k][1], lost[k][1]),
            "lost_never_hit": lost[k][0], "lost_hit": lost[k][1],
        }
    s = {
        "run": os.path.basename(os.path.normpath(run_dir)),
        "log_mb": round(os.path.getsize(path) / 2**20, 1),
        "duration_s": round(t_end, 1),
        "events": dict(sorted(counts.items())),
        "checks": checks,
        "check_details": {
            "log_queries": q_tok, "metrics_queries": m_q,
            "log_hits": q_hit, "metrics_hits": m_h,
            "preempted_admissions": q_pre,
            "requests": len(reqs), "requests_with_hit_mismatch": len(bad_reqs),
            "example_mismatch": [(r, q_hits_by_req[r], h_by_req[r]) for r in bad_reqs[:3]],
            "unmatched_evictions": e_unmatched,
        },
        "token_hit_rate": round(q_hit / q_tok, 4) if q_tok else None,
        "hits_on_free_blocks": h_free,
        "hits_on_blocks_in_use": h_shared,
        "duplicate_registrations": duplicates,
        "missed_prompt_tokens": q_tok - q_hit,
        "evicted": by_kind,
        "evicted_age_s": {"p50": pct(evict_age, 50), "p90": pct(evict_age, 90)},
        "free_queue_survival_s": {"p10": pct(evict_idle, 10), "p50": pct(evict_idle, 50),
                                  "p90": pct(evict_idle, 90)},
        "evicted_prompt_position": {
            "p50": pct(evict_pos, 50),
            "first_block_frac": round(float((evict_pos == 0).mean()), 4) if len(evict_pos) else None},
    }
    with open(os.path.join(run_dir, "eventlog_summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--block-size", type=int, default=16)
    a = p.parse_args()
    ok = True
    for d in a.run_dirs:
        if not os.path.exists(os.path.join(d, "kv_events.tsv")):
            print(f"skip {d}: no kv_events.tsv")
            continue
        s = analyze(d, a.block_size)
        good = all(s["checks"].values())
        ok &= good
        cd = s["check_details"]
        print(f"\n=== {s['run']}  ({s['log_mb']} MB, {s['duration_s']} s)")
        print(f"  checks: {'ALL PASS' if good else 'FAIL'}  {s['checks']}")
        print(f"    log vs /metrics: queries {cd['log_queries']} vs {cd['metrics_queries']}, "
              f"hits {cd['log_hits']} vs {cd['metrics_hits']}")
        print(f"    requests {cd['requests']}, hit mismatches {cd['requests_with_hit_mismatch']}, "
              f"unmatched evictions {cd['unmatched_evictions']}, preempted admissions {cd['preempted_admissions']}")
        print(f"  token hit rate {s['token_hit_rate']}  events {s['events']}")
        print(f"  hits on free blocks {s['hits_on_free_blocks']}, on blocks in use {s['hits_on_blocks_in_use']}, "
              f"duplicate registrations {s['duplicate_registrations']}")
        for k, e in s["evicted"].items():
            print(f"  evicted {k:6s} {e['evictions']:7d}: never hit {e['never_hit_frac']}, "
                  f"recomputed later {e['recomputed_frac']} ({e['recomputed_tokens']} tokens), "
                  f"comeback gap s {e['comeback_gap_s']}")
            print(f"         came back later: {e['came_back_frac_if_never_hit']} of {e['lost_never_hit']} "
                  f"never hit, {e['came_back_frac_if_hit']} of {e['lost_hit']} hit at least once")
        print(f"  missed prompt tokens {s['missed_prompt_tokens']}  "
              f"free-queue survival s {s['free_queue_survival_s']}")
        print(f"  evicted prompt position {s['evicted_prompt_position']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
