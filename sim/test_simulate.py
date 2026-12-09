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


def _write_run(tmp_path, chains, send_order=None):
    """A run directory whose log admits `chains` in order (no hits, freed right
    away) and whose requests.jsonl says when each was sent."""
    import json
    lines = ["# kv_event_log v1\n", "t\tev\treq\tblk\tpos\thash\textra\n"]
    t = [1.0]

    def e(ev, req, blk=-1, pos=-1, h="-", extra=""):
        t[0] += 0.01
        lines.append(f"{t[0]:.3f}\t{ev}\t{req}\t{blk}\t{pos}\t{h}\t{extra}\n")

    rows = []
    for i, chain in enumerate(chains):
        req = f"r{i}"
        n = 16 * len(chain) + 1 + i % 15  # lengths differ within the match window
        for p in range(len(chain)):
            e("A", req, 1)
        e("A", req, 1)  # partial last block
        for p, h in enumerate(chain):
            e("C", req, 1, p, h)
        e("Q", req, extra=f"{n},0,0")
        rows.append({"req_id": i, "doc_id": chain[0], "phase": "before", "prefix_len": 16 * len(chain),
                     "start_s": t[0] - 1.0 - 0.005, "prompt_tokens": n})
        for p in reversed(range(len(chain))):
            e("F", req, 1, p, chain[p], "tail")
        e("F", req, 1, -1, "-", "head")
    (tmp_path / "kv_events.tsv").write_text("".join(lines))
    order = send_order or range(len(rows))
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(rows[i]) + "\n" for i in order))
    return tmp_path


def test_align_matches_admissions_to_sent_requests(tmp_path):
    import align
    chains = [["x0"], ["y0"], ["z0"], ["w0"]]
    run = _write_run(tmp_path, chains, send_order=[1, 0, 2, 3])  # file order does not matter
    lives, actions, _, times = logtrace.load(run / "kv_events.tsv", with_times=True)
    a = align.align(str(run), lives, actions, times)
    assert a["stats"]["matched"] == 4 and a["stats"]["unmatched"] == 0
    assert [a["row"][li]["doc_id"] for li in range(4)] == ["x0", "y0", "z0", "w0"]
    assert a["stats"]["wait_ms"][50] < 50  # admitted right after arrival


def test_oracle_popularity_keeps_the_popular_prefix(tmp_path):
    import align
    chains = [["x0"], ["y0"], ["z0"], ["w0"], ["x0"], ["x0"]]
    run = _write_run(tmp_path, chains)
    lives, actions, _, times = logtrace.load(run / "kv_events.tsv", with_times=True)
    ctx = align.align(str(run), lives, actions, times)
    lru = Simulator(4, policies.make("lru")).run(lives, actions, times)
    orc = Simulator(4, policies.make("oracle_pop", lives=lives, actions=actions, ctx=ctx)).run(lives, actions, times)
    assert lru["hit_tokens"] == 16   # LRU evicted x0 before it came back
    assert orc["hit_tokens"] == 32   # x0 is needed 3 times in this regime: kept


def test_align_survives_a_request_missing_from_the_log(tmp_path):
    import json
    import align
    chains = [[f"d{i}"] for i in range(30)]
    run = _write_run(tmp_path, chains)
    rows = [json.loads(l) for l in (run / "requests.jsonl").read_text().splitlines()]
    ghost = dict(rows[5], req_id=99, prompt_tokens=7, start_s=rows[5]["start_s"] + 0.001)
    rows.insert(6, ghost)  # sent, but never admitted (e.g. it failed)
    (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    lives, actions, _, times = logtrace.load(run / "kv_events.tsv", with_times=True)
    a = align.align(str(run), lives, actions, times)
    assert a["stats"]["matched"] == 30 and a["stats"]["unmatched"] == 0
    assert a["stats"]["requests_never_admitted"] == 1
    assert a["stats"]["wait_ms"][99] < 50


def test_lookahead_protects_what_the_next_request_needs():
    # 2 usable blocks: y0 is used twice, x0 once; z0 needs a block; then x0 again.
    lives, actions = _toy([["y0"], ["y0"], ["x0"], ["z0"], ["x0"]])
    df = Simulator(3, policies.make("df30")).run(lives, actions)
    la = Simulator(3, policies.make("df30la100", lives=lives, actions=actions)).run(lives, actions)
    assert df["hit_tokens"] == 16   # frequency keeps y0 and evicts x0
    assert la["hit_tokens"] == 32   # it sees x0 coming and evicts y0 instead


def test_hint_protects_the_hinted_document(tmp_path):
    import align
    # same story as the lookahead test (every request here also takes a partial
    # block, hence 3 usable blocks), but the warning comes as an application hint
    # 1 s before x0's request is sent
    run = _write_run(tmp_path, [["y0"], ["y0"], ["x0"], ["z0"], ["x0"]])
    lives, actions, _, times = logtrace.load(run / "kv_events.tsv", with_times=True)
    ctx = align.align(str(run), lives, actions, times)
    df = Simulator(4, policies.make("df30")).run(lives, actions, times)
    hint = Simulator(4, policies.make("df30h1k1", lives=lives, actions=actions, ctx=ctx)).run(lives, actions, times)
    none = Simulator(4, policies.make("df30h1k1p0", lives=lives, actions=actions, ctx=ctx)).run(lives, actions, times)
    assert df["hit_tokens"] == 16
    assert hint["hit_tokens"] == 32
    assert none["hit_tokens"] == df["hit_tokens"]  # 0% of requests send hints: same as df30


def test_queue_protection_from_logged_arrivals():
    # a0 is asked for twice, b0 once. A request for b0 arrives (and waits)
    # before z needs 3 blocks in a 4-block cache: df would evict b0, the
    # queue-protected version evicts a0 and the waiting request then hits.
    lives, actions = _toy([["a0"], ["a0"], ["b0"], ["z0", "z1", "z2"], ["b0"]])
    z_admit = next(a for a in actions if a[1] == "admit" and a[2] == 3)
    actions.append((z_admit[0] - 0.5, "arrive", 4, None))
    actions.sort(key=lambda a: a[0])
    assert policies.needs_align("df30q", actions) is False
    df = Simulator(5, policies.make("df30")).run(lives, actions)
    q = Simulator(5, policies.make("df30q", lives=lives, actions=actions)).run(lives, actions)
    assert df["hit_tokens"] == 16      # only a0's second request
    assert q["hit_tokens"] == 32       # and the waiting request's b0
    assert q["policy_stats"]["arrivals"] == 1


def test_v2_log_release_without_free_lines(tmp_path):
    # r2 shares r1's only full block and has no block of its own: its release
    # frees nothing, so only the X line shows it. Without X, r2 would hold the
    # block forever in the replay.
    lines = ["# kv_event_log v2\n", "t\tev\treq\tblk\tpos\thash\textra\n"]

    def e(ev, req, blk=-1, pos=-1, h="-", extra=""):
        lines.append(f"{len(lines)}.0\t{ev}\t{req}\t{blk}\t{pos}\t{h}\t{extra}\n")

    e("W", "r1", extra="16")
    e("D", "r1", extra="17,0")
    e("A", "r1", 1)
    e("A", "r1", 2)
    e("C", "r1", 1, 0, "a0")
    e("Q", "r1", extra="17,0,0")
    e("W", "r2", extra="17")
    e("D", "r2", extra="17,16")
    e("H", "r2", 1, 0, "a0", "shared")
    e("A", "r2", 3)
    e("Q", "r2", extra="17,16,0")
    e("X", "r2")
    e("F", "r2", 3, -1, "-", "head")
    e("X", "r1")
    e("F", "r1", 2, -1, "-", "head")
    e("F", "r1", 1, 0, "a0", "tail")
    path = tmp_path / "kv_events.tsv"
    path.write_text("".join(lines))
    lives, actions, problems, times = logtrace.load(path, with_times=True)
    assert [l.req for l in lives] == ["r1", "r2"]
    assert not problems
    kinds = [(a[1], lives[a[2]].req) for a in actions]
    assert kinds == [("arrive", "r1"), ("admit", "r1"), ("prompt", "r1"), ("extra", "r1"),
                     ("preg", "r1"), ("arrive", "r2"), ("admit", "r2"), ("extra", "r2"),
                     ("free", "r2"), ("free", "r1")]
    assert lives[0].reg_seq == {0: 4}  # registered at its C line
    sim = Simulator(4, policies.LRU())
    s = sim.run(lives, actions, times)
    assert s["lives_hit_differs"] == 0
    assert sim.ref[1] == 0  # block 1 was released by both


def test_df_inherit_starts_a_new_hash_at_its_parents_time():
    p = policies.make("df30i")
    assert p.name == "df30i" and p.inherit
    assert policies.make("df30").name == "df30" and not policies.make("df30").inherit
    assert policies.needs_align("df30qi", [(0, "arrive", 0, None)]) is False
    sim = Simulator(4, p)
    sim.t = 100.0
    p.f["a"] = (2.0, 50.0)
    sim._register(1, "b", 1, parent="a")
    assert p.f["b"] == (1.0, 50.0)       # count 1 at the parent's time
    assert p._key("b") < p._key("a")
    sim._register(2, "c", 0, parent=None)
    assert p.f["c"] == (1.0, 100.0)      # no parent: counted now


def test_life_preempted_mid_prefill_gets_its_chain_from_a_later_life(tmp_path):
    # r1 (2 full prompt blocks + 1 token) is preempted after its first chunk (block a0 only),
    # then readmitted: it hits a0 and computes a1. vLLM looked up and counted the full chain
    # in both lives, so the first life's chain must be [a0, a1] too.
    lines = ["# kv_event_log v2\n", "t\tev\treq\tblk\tpos\thash\textra\n"]

    def e(ev, req, blk=-1, pos=-1, h="-", extra=""):
        lines.append(f"{len(lines)}.0\t{ev}\t{req}\t{blk}\t{pos}\t{h}\t{extra}\n")

    e("W", "r1", extra="33")
    e("D", "r1", extra="33,0")
    e("A", "r1", 1)
    e("C", "r1", 1, 0, "a0")
    e("Q", "r1", extra="33,0,0")
    e("X", "r1")
    e("F", "r1", 1, 0, "a0", "tail")
    e("D", "r1", extra="33,16")
    e("H", "r1", 1, 0, "a0", "free")
    e("A", "r1", 2)
    e("A", "r1", 3)
    e("C", "r1", 2, 1, "a1")
    e("Q", "r1", extra="33,16,1")
    e("X", "r1")
    e("F", "r1", 3, -1, "-", "head")
    e("F", "r1", 2, 1, "a1", "tail")
    e("F", "r1", 1, 0, "a0", "tail")
    path = tmp_path / "kv_events.tsv"
    path.write_text("".join(lines))
    lives, actions, problems, times = logtrace.load(path, with_times=True)
    assert [l.chain for l in lives] == [["a0", "a1"], ["a0", "a1"]]
    assert problems == {"chain_filled_from_other_lives": 1}
    s = Simulator(5, policies.LRU()).run(lives, actions, times)
    assert s["lives_hit_differs"] == 0
