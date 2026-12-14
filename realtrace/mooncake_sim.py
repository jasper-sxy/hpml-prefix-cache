"""Turn a Mooncake trace into the simulator's input (sim/simulate.py: lives, actions, times).

The simulator normally replays a vLLM block event log (Phase 4), whose admission and release
times come from a real GPU run. A Mooncake trace has no such log, only, per request:
arrival time, input and output length, and the hash of every 512-token prefix block. So we
build the timeline ourselves:

  - admission = arrival (no queueing: the trace's own arrival rate is low, 3-7 req/s, and the
    cache sizes we simulate are large; queue protection therefore has nothing to protect and
    our policy "df30qi" reduces to "df30i");
  - the request holds its blocks for prefill + decode time, from a linear cost model; the
    defaults are our Phase 3.4 measurements for Qwen2.5-3B on the RTX 4080 SUPER (61.5 ms per
    1k prefill tokens, 9.6 ms per decode step); they only decide how long blocks stay pinned;
  - block size 512 tokens, the trace's own granularity: two requests can share a prefix only
    in whole 512-token blocks, so finer blocks would add nothing but cost;
  - full prompt blocks get the trace's hash ids (cacheable); the partial last prompt block and
    the output tokens take extra blocks without a hash (never reused, freed to the front, as
    vLLM does with unfilled blocks); we do not know whether a later turn reuses a previous
    answer, the trace's hash ids already encode that through the next prompt.

Releases at the same instant as an admission are replayed first.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
from logtrace import Life  # noqa: E402

BLOCK = 512


def load_trace(path, limit_s=None):
    with open(path) as f:
        reqs = [json.loads(line) for line in f if line.strip()]
    reqs.sort(key=lambda r: r["timestamp"])
    if limit_s is not None:
        t0 = reqs[0]["timestamp"]
        reqs = [r for r in reqs if (r["timestamp"] - t0) / 1000 <= limit_s]
    return reqs


def hold_seconds(r, prefill_ms_per_ktok=61.5, decode_ms_per_token=9.6):
    return (prefill_ms_per_ktok * r["input_length"] / 1000 + decode_ms_per_token * r["output_length"]) / 1000


def build(reqs, prefill_ms_per_ktok=61.5, decode_ms_per_token=9.6, arrivals=True):
    """Return (lives, actions, times) for Simulator(...).run(lives, actions, times)."""
    lives, events = [], []
    t0 = reqs[0]["timestamp"]
    for li, r in enumerate(reqs):
        n = r["input_length"]
        chain = list(r["hash_ids"][: n // BLOCK])
        lives.append(Life(req=str(li), n_tokens=n, preempted=0, log_hit_tokens=0, chain=chain,
                          log_hit_blocks=0, block_size=BLOCK))
        t = (r["timestamp"] - t0) / 1000
        sub = 0
        if arrivals:
            events.append((t, 1, li, sub, "arrive", None)); sub += 1
        events.append((t, 1, li, sub, "admit", None)); sub += 1
        for pos in range(len(chain)):
            events.append((t, 1, li, sub, "prompt", pos)); sub += 1
        extra = math.ceil((n + r["output_length"]) / BLOCK) - len(chain)
        for _ in range(extra):
            events.append((t, 1, li, sub, "extra", None)); sub += 1
        events.append((t + hold_seconds(r, prefill_ms_per_ktok, decode_ms_per_token), 0, li, 0, "free", None))
    events.sort(key=lambda e: e[:4])
    actions = [(seq, kind, li, arg) for seq, (_, _, li, _, kind, arg) in enumerate(events)]
    times = [e[0] for e in events]
    return lives, actions, times
