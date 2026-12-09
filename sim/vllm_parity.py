"""Block-by-block parity between our vLLM eviction policies and the simulator.

Drives a vLLM KVCacheManager (fork) with a random workload: requests arrive,
wait in a FIFO queue, are admitted when they fit, decode, and finish. The
event log is on, with a fake clock that advances by random steps (so decay
matters). Then the log is replayed in the simulator with the same policy;
hits must be identical for every admission.

    PYTHONPATH=<fork> python vllm_parity.py <sim dir> <policy> <half_life> <queue 0|1> <sim name>
        [seed] [KEY=VALUE ...]      (extra environment, e.g. KV_EVICT_SLRU_FRAC=0.75)

PARITY_CHUNK=N prefills at most N tokens per request per step (chunked prefill, as vLLM does
under load), and PARITY_PREEMPT=P preempts a random running request with probability P per
step, often in the middle of its prefill (Phase 6.6: that leaves lives whose prompt chain is
only partly known in the log).
"""
import os
import random
import sys
import tempfile
import types

sim_dir, policy, half_life, queue, sim_name = sys.argv[1:6]
env_extra = [a for a in sys.argv[6:] if "=" in a]
rest = [a for a in sys.argv[6:] if "=" not in a]
seed = int(rest[0]) if rest else 0
tmp = tempfile.mkdtemp()
log_path = os.path.join(tmp, "kv_events.tsv")
os.environ.update(KV_EVICT_POLICY=policy, KV_EVICT_HALF_LIFE=half_life,
                  KV_EVICT_QUEUE_PROTECT=queue, KV_EVENT_LOG=log_path)
os.environ.update(a.split("=", 1) for a in env_extra)

import time as real_time  # noqa: E402

from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core import kv_event_log  # noqa: E402
from vllm.v1.core.kv_cache_utils import init_none_hash  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402

from tests.v1.core.test_prefix_caching import (  # noqa: E402
    make_kv_cache_config, make_kv_cache_manager, make_request)

clock = [1000.0]
kv_event_log.time = types.SimpleNamespace(
    monotonic=lambda: clock[0], time=real_time.time, sleep=real_time.sleep)
init_none_hash(sha256)
BS, NB = 16, 48
m = make_kv_cache_manager(make_kv_cache_config(BS, NB), max_model_len=8192,
                          enable_caching=True, hash_block_size=BS)
pol = m.block_pool.evict_policy
print("policy:", None if pol is None else pol.describe())

rng = random.Random(seed)
docs = [[rng.randrange(1, 5000) for _ in range(rng.randint(1, 6) * BS)] for _ in range(14)]
weights = [1 / (i + 1) ** 0.9 for i in range(len(docs))]
CHUNK = int(os.environ.get("PARITY_CHUNK", "0"))
PREEMPT = float(os.environ.get("PARITY_PREEMPT", "0"))
waiting, running, rid = [], [], 0
for step in range(4000):
    clock[0] += rng.expovariate(1 / 0.05)
    for _ in range(rng.choice([0, 0, 1, 1, 2])):  # arrivals
        prompt = rng.choices(docs, weights)[0] + [rng.randrange(1, 5000) for _ in range(rng.randint(0, 40))]
        if rng.random() < 0.1:  # sometimes an exact multiple of the block size
            prompt = prompt[: max(BS, len(prompt) // BS * BS)]
        req = make_request(str(rid), prompt, BS, sha256)
        rid += 1
        m.on_request_arrival(req)
        waiting.append(req)
    # admit from the head of the queue while it fits
    while waiting and len(running) < 6:
        req = waiting[0]
        comp, n, _ = m.get_computed_blocks(req)
        new = req.num_tokens - n if not CHUNK else min(CHUNK, req.num_tokens - n)
        if m.allocate_slots(req, new, n, comp) is None:
            break
        m.record_prefix_cache_stats(req, n)
        waiting.pop(0)
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens = n + new
        running.append(req)
    # preemption (vLLM frees all blocks and puts the request back at the head)
    if running and PREEMPT and rng.random() < PREEMPT:
        req = rng.choice(running)
        running.remove(req)
        m.free(req)
        req.status = RequestStatus.PREEMPTED
        req.num_computed_tokens = 0
        req.num_preemptions += 1
        waiting.insert(0, req)
    # continue prefill, decode, or finish
    for req in list(running):
        if req.num_computed_tokens < req.num_tokens:  # chunked prefill
            new = min(CHUNK, req.num_tokens - req.num_computed_tokens)
            if m.allocate_slots(req, new) is not None:
                req.num_computed_tokens += new
            continue
        r = rng.random()
        if r < 0.25:
            running.remove(req)
            m.free(req)
        elif r < 0.6:
            req.append_output_token_ids(rng.randrange(1, 5000))
            if m.allocate_slots(req, 1) is not None:
                req.num_computed_tokens += 1
for req in running:
    m.free(req)
m.block_pool.evlog.close()

sys.path.insert(0, sim_dir)
import logtrace  # noqa: E402
import policies  # noqa: E402
from simulate import Simulator  # noqa: E402

lives, actions, problems, times = logtrace.load(log_path, with_times=True)
p = policies.make(sim_name, lives=lives, actions=actions)
s = Simulator(NB, p).run(lives, actions, times)
same = s["hit_tokens"] == s["log_hit_tokens"] and s["lives_hit_differs"] == 0
extra = f" protected victims vllm={pol.victims_protected} sim={s['policy_stats'].get('victims_protected')}" \
    if hasattr(pol, "victims_protected") else ""
print(f"{policy} hl={half_life} q={queue}{''.join(' ' + a for a in env_extra)} vs sim {sim_name}: lives {s['lives']}, hit rate "
      f"{s['token_hit_rate']} vs real {s['log_token_hit_rate']}, evictions {s['evictions']}, "
      f"differ {s['lives_hit_differs']}, problems {dict(problems)}{extra} -> "
      f"{'IDENTICAL' if same else 'DIFFERENT'}")
sys.exit(0 if same else 1)
