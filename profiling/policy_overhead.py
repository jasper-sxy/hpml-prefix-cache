"""Phase 6.5: CPU cost of each eviction policy inside vLLM's KV cache manager.

Replays a trace through our fork's KVCacheManager (no GPU, no model) with a
simple engine model, once per policy, and times every call the scheduler makes
into the manager:

    lookup   get_computed_blocks          (prefix-cache lookup at admission)
    admit    allocate_slots, admission    (touch hits, pop victims, register)
    decode   allocate_slots, one token    (a new block every 16 tokens)
    free     free                         (blocks back to the policy)
    arrive   on_request_arrival           (W hook; queue protection)

Engine model, per step: admit waiting requests in arrival order while blocks
and the batch limit (max_num_seqs) allow, prefill the whole prompt in that
step, decode one token for every running request, finish after max_tokens.
Step length follows the Phase 3.4 cost model (9.6 ms + 61.5 ms per 1,000
prefill tokens + 0.17 ms per decoding request), which drives arrivals and the
clock that decayed frequency sees. Same request sequence for every policy, so
the per-call times are directly comparable; hit rates differ by policy.

    cd third_party/vllm
    PYTHONPATH=$PWD python ../../profiling/policy_overhead.py \
        ../../workload/traces/Qwen__Qwen2.5-3B-Instruct/L1024_a0.9_r12.0_T300_s0.jsonl
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

CALLS = ["lookup", "admit", "decode", "free", "arrive"]
POLICIES = {
    "lru": {},
    "lru_iface": {},
    "df": {"KV_EVICT_HALF_LIFE": "30", "KV_EVICT_QUEUE_PROTECT": "1"},
    "slru": {"KV_EVICT_SLRU_FRAC": "0.75"},
    "s3fifo": {"KV_EVICT_S3FIFO_THRESHOLD": "1"},
}
KEYS = ["KV_EVICT_POLICY", "KV_EVICT_HALF_LIFE", "KV_EVICT_QUEUE_PROTECT",
        "KV_EVICT_SLRU_FRAC", "KV_EVICT_S3FIFO_THRESHOLD", "KV_EVENT_LOG"]


def load_trace(path, limit):
    recs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            recs.append((r["t"], r["prompt_ids"], r["max_tokens"]))
            if limit and len(recs) >= limit:
                break
    return recs


def run(policy, trace, blocks, max_seqs, bs):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.request import RequestStatus

    from tests.v1.core.test_prefix_caching import (
        make_kv_cache_config, make_kv_cache_manager, make_request)

    for k in KEYS:
        os.environ.pop(k, None)
    os.environ["KV_EVICT_POLICY"] = policy
    os.environ.update(POLICIES[policy])
    init_none_hash(sha256)
    m = make_kv_cache_manager(make_kv_cache_config(bs, blocks), max_model_len=8192,
                              enable_caching=True, hash_block_size=bs)
    pol = m.block_pool.evict_policy
    clock = [0.0]
    if pol is not None:
        pol.clock = lambda: clock[0]

    # requests (and their block hashes) are built before timing starts
    reqs = [make_request(str(i), ids, bs, sha256) for i, (_, ids, _) in enumerate(trace)]
    times = {c: [] for c in CALLS}
    pc = time.perf_counter_ns
    waiting, running, nxt = [], [], 0
    left = {}
    q_tok = h_tok = 0
    steps = 0
    step_kv_ns = []
    gc.collect()
    gc.disable()
    try:
        while nxt < len(trace) or waiting or running:
            # arrivals up to now; jump ahead when idle
            if not waiting and not running and nxt < len(trace) and trace[nxt][0] > clock[0]:
                clock[0] = trace[nxt][0]
            step_ns = 0
            while nxt < len(trace) and trace[nxt][0] <= clock[0]:
                r = reqs[nxt]
                t0 = pc(); m.on_request_arrival(r); dt = pc() - t0
                times["arrive"].append(dt); step_ns += dt
                waiting.append(r)
                left[r.request_id] = trace[nxt][2]
                nxt += 1
            prefill = 0
            while waiting and len(running) < max_seqs:
                r = waiting[0]
                t0 = pc(); comp, n, _ = m.get_computed_blocks(r); dt = pc() - t0
                times["lookup"].append(dt); step_ns += dt
                t0 = pc(); out = m.allocate_slots(r, r.num_tokens - n, n, comp); dt = pc() - t0
                if out is None:
                    break
                times["admit"].append(dt); step_ns += dt
                waiting.pop(0)
                r.status = RequestStatus.RUNNING
                r.num_computed_tokens = r.num_tokens
                q_tok += r.num_tokens
                h_tok += n
                prefill += r.num_tokens - n
                running.append(r)
            decoding = len(running)
            for r in list(running):
                left[r.request_id] -= 1
                if left[r.request_id] <= 0:
                    running.remove(r)
                    t0 = pc(); m.free(r); dt = pc() - t0
                    times["free"].append(dt); step_ns += dt
                    continue
                r.append_output_token_ids(1)
                t0 = pc(); out = m.allocate_slots(r, 1); dt = pc() - t0
                times["decode"].append(dt); step_ns += dt
                if out is not None:
                    r.num_computed_tokens += 1
            step_kv_ns.append(step_ns)
            steps += 1
            clock[0] += (9.6 + 61.5 * prefill / 1000 + 0.17 * decoding) / 1000
    finally:
        gc.enable()
    res = {"policy": policy, "describe": None if pol is None else pol.describe(),
           "requests": len(trace), "steps": steps, "sim_seconds": round(clock[0], 1),
           "token_hit_rate": round(h_tok / q_tok, 4) if q_tok else None,
           "kv_us_per_step_mean": round(statistics.fmean(step_kv_ns) / 1000, 2),
           "kv_us_per_step_p99": round(sorted(step_kv_ns)[int(0.99 * (len(step_kv_ns) - 1))] / 1000, 2)}
    for c in CALLS:
        v = sorted(times[c])
        res[c] = {"n": len(v),
                  "mean_us": round(statistics.fmean(v) / 1000, 2) if v else None,
                  "p99_us": round(v[int(0.99 * (len(v) - 1))] / 1000, 2) if v else None}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--blocks", type=int, default=1600)
    p.add_argument("--max-seqs", type=int, default=64)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="first N requests only")
    p.add_argument("--policies", default=",".join(POLICIES))
    p.add_argument("--repeat", type=int, default=2, help="runs per policy (best mean kept)")
    p.add_argument("--json", help="write results here")
    a = p.parse_args()
    sys.path.insert(0, os.getcwd())
    trace = load_trace(a.trace, a.limit)
    out = []
    for pol in a.policies.split(","):
        best = None
        for _ in range(a.repeat):
            r = run(pol, trace, a.blocks, a.max_seqs, a.block_size)
            if best is None or r["kv_us_per_step_mean"] < best["kv_us_per_step_mean"]:
                best = r
        out.append(best)
        print(f"  {pol:10s} done: hit {best['token_hit_rate']}, KV manager {best['kv_us_per_step_mean']} us/step",
              file=sys.stderr)
    base = next((r for r in out if r["policy"] == "lru"), out[0])
    print(f"{len(trace)} requests, {a.blocks} blocks, max {a.max_seqs} running; times in microseconds "
          f"(best of {a.repeat})")
    hdr = f"  {'policy':10s}{'hit':>7s}{'us/step':>9s}{'p99':>8s}{'vs lru':>8s}"
    for c in CALLS:
        hdr += f"{c + ' mean':>13s}"
    print(hdr)
    for r in out:
        line = (f"  {r['policy']:10s}{r['token_hit_rate']:>7.4f}{r['kv_us_per_step_mean']:>9.1f}"
                f"{r['kv_us_per_step_p99']:>8.1f}"
                f"{r['kv_us_per_step_mean'] - base['kv_us_per_step_mean']:>+8.1f}")
        for c in CALLS:
            v = r[c]["mean_us"]
            line += f"{'-' if v is None else f'{v:.1f}':>13s}"
        print(line)
    print("  us/step = time the scheduler spends in the KV cache manager per engine step "
          "(an engine step on the GPU takes about 15-30 ms at 12 req/s)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
