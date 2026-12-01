"""Replay vLLM's test_evict scenario, written as the event log vLLM emits for it.

    python -m pytest -q sim/test_simulate.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logtrace  # noqa: E402
import policies  # noqa: E402
from simulate import Simulator  # noqa: E402


def write_log(path):
    lines = ["# kv_event_log v1\n", "t\tev\treq\tblk\tpos\thash\textra\n"]

    def e(ev, req, blk=-1, pos=-1, h="-", extra=""):
        lines.append(f"{len(lines)}\t{ev}\t{req}\t{blk}\t{pos}\t{h}\t{extra}\n")

    # req0: 87 tokens -> blocks 1-6 (1-5 full), then Q
    for b in range(1, 7):
        e("A", "0", b)
    for b in range(1, 6):
        e("C", "0", b, b - 1, f"a{b - 1}")
    e("Q", "0", extra="87,0,0")
    # req1: 48 tokens -> blocks 7-9
    for b in (7, 8, 9):
        e("A", "1", b)
    for i, b in enumerate((7, 8, 9)):
        e("C", "1", b, i, f"b{i}")
    e("Q", "1", extra="48,0,0")
    # free req0, then req1 (last-to-first)
    e("F", "0", 6, -1, "-", "head")
    for b in (5, 4, 3, 2, 1):
        e("F", "0", b, b - 1, f"a{b - 1}", "tail")
    for i, b in ((2, 9), (1, 8), (0, 7)):
        e("F", "1", b, i, f"b{i}", "tail")
    # req2: 35 tokens, hits a0 a1, one new block (6)
    e("H", "2", 1, 0, "a0", "free")
    e("H", "2", 2, 1, "a1", "free")
    e("A", "2", 6)
    e("Q", "2", extra="35,32,0")
    # req3: 48 new tokens -> blocks 10, 5, 4 (evicting a4, a3)
    e("E", "3", 5, 4, "a4")
    e("E", "3", 4, 3, "a3")
    for b in (10, 5, 4):
        e("A", "3", b)
    for i, b in enumerate((10, 5, 4)):
        e("C", "3", b, i, f"c{i}")
    e("Q", "3", extra="48,0,0")
    # req4: same first 4 blocks as req0 (a0..a3) + 7 tokens: under LRU only a0-a2 remain
    e("H", "4", 1, 0, "a0", "shared")
    e("H", "4", 2, 1, "a1", "shared")
    e("H", "4", 3, 2, "a2", "free")
    e("E", "4", 9, 2, "b2")
    e("E", "4", 8, 1, "b1")
    e("A", "4", 9)
    e("A", "4", 8)
    e("C", "4", 9, 3, "a3")
    e("Q", "4", extra="71,48,0")
    with open(path, "w") as f:
        f.writelines(lines)


def test_lru_replay_matches_vllm(tmp_path):
    log = tmp_path / "kv_events.tsv"
    write_log(log)
    lives, actions, problems = logtrace.load(log)
    assert [l.req for l in lives] == ["0", "1", "2", "3", "4"]
    assert problems["life_without_free"] == 3  # req2-4 still running at the end
    sim = Simulator(11, policies.LRU())
    s = sim.run(lives, actions)
    assert s["hit_tokens"] == s["log_hit_tokens"] == 32 + 48
    assert s["lives_hit_differs"] == 0
    assert s["hits_from_free"] == 3 and s["hits_in_use"] == 2
    # evictions: a4, a3 (req3) and b2, b1 (req4)
    assert s["evictions"] == 4
    assert s["overflow_blocks"] == 0


def test_bigger_cache_hits_more(tmp_path):
    log = tmp_path / "kv_events.tsv"
    write_log(log)
    lives, actions, _ = logtrace.load(log)
    s = Simulator(20, policies.LRU()).run(lives, actions)
    # nothing is evicted, so req4 also hits a3
    assert s["evictions"] == 0
    assert s["hit_tokens"] == 32 + 64
    assert s["lives_hit_differs"] == 1


def test_belady_keeps_what_is_needed_next(tmp_path):
    log = tmp_path / "kv_events.tsv"
    write_log(log)
    lives, actions, _ = logtrace.load(log)
    pol = policies.make("belady", lives=lives, actions=actions)
    s = Simulator(11, pol).run(lives, actions)
    # req3 needs 3 blocks: Belady takes the empty block 10, then a4 and b2,
    # which no later request needs (deepest first), and keeps a2, a3 for req4,
    # so req4 hits 4 blocks instead of 3
    assert s["hit_tokens"] == 32 + 64
    assert s["overflow_blocks"] == 0


def _toy(lives_spec):
    """lives_spec: list of chains; every life is admitted, computes its misses, frees."""
    lives, actions, seq = [], [], 0
    for chain in lives_spec:
        li = len(lives)
        lives.append(logtrace.Life(str(li), 16 * len(chain) + 1, 0, 0, list(chain), 0))
        actions.append((seq, "admit", li, None))
        for pos in range(len(chain)):
            seq += 1
            actions.append((seq, "prompt", li, pos))
        seq += 1
        actions.append((seq, "free", li, None))
        seq += 1
    return lives, actions


def test_slru_protects_a_block_that_was_hit():
    # x0 is computed, then hit once; y0 is computed once; then a request needs
    # 3 new blocks in a 4-block cache, and finally x0 is asked for again.
    lives, actions = _toy([["x0"], ["x0"], ["y0"], ["z0", "z1", "z2"], ["x0"]])
    lru = Simulator(5, policies.make("lru")).run(lives, actions)
    slru = Simulator(5, policies.make("slru50")).run(lives, actions)
    assert lru["hit_tokens"] == 16           # LRU evicted x0 (oldest)
    assert slru["hit_tokens"] == 32          # SLRU evicted y0 (never hit) instead
    # LRU also has to recompute x0 at the end, which evicts one more block
    assert (lru["evictions"], slru["evictions"]) == (2, 1)


def test_ghost_protects_content_that_came_back():
    # 3 usable blocks. x0 is evicted, then computed again (a ghost hit), then
    # newer never-hit blocks compete with it; finally x0 is asked for again.
    lives, actions = _toy([["x0"], ["a0", "a1", "a2"], ["x0"], ["c0", "c1"], ["d0"], ["x0"]])
    plain = Simulator(4, policies.make("slru50")).run(lives, actions)
    ghost = Simulator(4, policies.make("slru50g")).run(lives, actions)
    assert plain["hit_tokens"] == 0
    assert ghost["hit_tokens"] == 16
    assert ghost["policy_stats"]["ghost_hits"] == 1


def test_frequency_keeps_the_popular_block():
    # 2 usable blocks. x0 is used twice, y0 once; z0 needs one block.
    lives, actions = _toy([["x0"], ["x0"], ["y0"], ["z0"], ["x0"]])
    lru = Simulator(3, policies.make("lru")).run(lives, actions)
    assert lru["hit_tokens"] == 16  # only the second x0; LRU then evicts x0
    for name in ("lfu", "df60"):
        s = Simulator(3, policies.make(name)).run(lives, actions)
        assert s["hit_tokens"] == 32, name  # evicts y0 (count 1) instead of x0 (count 2)


def test_s3fifo_moves_a_hit_block_to_main():
    lives, actions = _toy([["x0"], ["x0"], ["y0"], ["z0", "z1", "z2"], ["x0"]])
    s1 = Simulator(5, policies.make("s3fifo")).run(lives, actions)
    s2 = Simulator(5, policies.make("s3fifo2")).run(lives, actions)
    assert s1["hit_tokens"] == 32  # x0 (hit once) moved to main, y0 evicted
    assert s2["hit_tokens"] == 16  # the paper's rule needs two hits: x0 evicted
    assert s1["policy_stats"]["moved_to_main"] == 1
