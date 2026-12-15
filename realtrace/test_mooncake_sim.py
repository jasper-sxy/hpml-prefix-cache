"""Checks for the Mooncake -> simulator conversion.

    python -m pytest -q realtrace/test_mooncake_sim.py
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import mooncake_sim as ms  # noqa: E402
import policies  # noqa: E402
import trace_stats  # noqa: E402
from simulate import Simulator  # noqa: E402


def run(reqs, blocks, policy="lru"):
    lives, actions, times = ms.build(reqs)
    pol = policies.make(policy, lives=lives, actions=actions)
    return Simulator(blocks, pol, block_size=ms.BLOCK).run(lives, actions, times)


def req(t, n, out, hashes):
    return {"timestamp": t, "input_length": n, "output_length": out, "hash_ids": hashes}


def test_shared_prefix_hits():
    # the README's example: two requests share their first 12 blocks
    a = req(0, 6955, 52, list(range(46, 58)) + [2353, 2354])
    b = req(30535, 6472, 26, list(range(46, 58)) + [2366])
    s = run([a, b], blocks=100)
    assert s["hit_tokens"] == 12 * 512
    assert s["overflow_blocks"] == 0


def test_last_token_never_hits():
    # identical 1024-token prompts: only (1024 - 1) // 512 = 1 block may hit
    a = req(0, 1024, 1, [1, 2])
    s = run([a, dict(a, timestamp=10_000)], blocks=100)
    assert s["hit_tokens"] == 512


def test_lookup_stops_at_first_miss():
    a = req(0, 2048, 1, [1, 2, 3, 4])
    b = req(10_000, 2048, 1, [1, 9, 3, 4])
    assert run([a, b], blocks=100)["hit_tokens"] == 512


def test_in_use_blocks_are_shared():
    # b arrives while a still holds its blocks: a hit on blocks in use
    a = req(0, 4096, 1000, list(range(8)))
    b = req(100, 4096, 1, list(range(8)))
    s = run([a, b], blocks=100)
    assert s["hit_tokens"] == 7 * 512 and s["hits_in_use"] == 7


def test_small_cache_evicts():
    # 3 blocks: a's 2 cached blocks are evicted by c before b comes back
    a = req(0, 1100, 1, [1, 2, 3])
    c = req(5_000, 1100, 1, [7, 8, 9])
    b = req(10_000, 1100, 1, [1, 2, 3])
    assert run([a, c, b], blocks=4)["hit_tokens"] == 0
    assert run([a, c, b], blocks=100)["hit_tokens"] == 2 * 512


def test_infinite_cache_matches_trace_stats():
    # with a cache that never fills, every policy must reach the trace's own ceiling
    paths = sorted(glob.glob(os.path.join(HERE, "data", "*_trace.jsonl")))
    if not paths:
        return  # traces not downloaded (realtrace/download.sh)
    reqs = ms.load_trace(paths[0], limit_s=300)
    ceiling = trace_stats.stats(reqs)["inf_cache_hit_rate"]
    for pol in ("lru", "df30i", "belady"):
        s = run(reqs, blocks=10_000_000, policy=pol)
        assert s["evictions"] == 0
        assert abs(s["token_hit_rate"] - ceiling) < 1e-4, (pol, s["token_hit_rate"], ceiling)
