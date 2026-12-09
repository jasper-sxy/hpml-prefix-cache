"""Turn a vLLM block event log (Phase 4) into a replayable trace.

The log records what really happened under LRU. For a simulation we keep what
does not depend on the eviction policy and drop what does:

kept (the request timeline, fixed by the real run):
  - when each request was admitted and when it released its blocks,
  - the hash of every full prompt block (its prefix chain),
  - when it needed extra blocks (the partial last prompt block, decode growth),
  - the hashes its decode blocks got when they filled up;
re-decided by the simulator (depends on the policy):
  - how many prompt blocks hit at admission, which blocks get evicted.

A request that was preempted has several "lives" (admitted -> blocks freed);
each life is replayed as its own admission, as vLLM does.

Logs from Phase 6 on (v2) also have W (request arrived, waiting), D
(admission decided) and X (request released its blocks) lines. With X a life
ends at its X line; without it, at its run of F lines, which misses a release
that freed no block because all of them were still shared. Then a life is admitted at its D line, every
request's arrival becomes an "arrive" action (for queue protection), and a
prompt block is registered at the time of its C line. These are exactly the
times vLLM's eviction policy used, so a replay can match it block by block.

Actions are ordered by their line number in the log, so the simulator sees
events in exactly the order vLLM produced them.
"""
import collections
import csv
import dataclasses


@dataclasses.dataclass
class Life:
    req: str
    n_tokens: int          # tokens at admission (prompt, plus output if re-admitted)
    preempted: int         # 1 if this admission followed a preemption
    log_hit_tokens: int    # what vLLM reported for this admission
    chain: list            # hash of every full prompt block, by position
    log_hit_blocks: int    # H events in this life (prefix length that hit under LRU)

    @property
    def max_hit_blocks(self):
        # vLLM always recomputes the last prompt token: hits <= (n - 1) // block_size
        return (self.n_tokens - 1) // self.block_size

    block_size: int = 16
    reg_seq: dict = dataclasses.field(default_factory=dict)  # prompt pos -> its C line
    v2: bool = False       # log v2: prompt blocks get their hash at the C line ("preg")


def load(path, block_size=16, with_times=False):
    """Return (lives, actions, problems), plus times[seq] (seconds) if with_times.

    actions: list of (seq, kind, life_index, arg) sorted by seq, kind in
      "arrive", "admit", "prompt" (arg = position), "extra", "preg" (v2 logs: a prompt
      block gets its hash, arg = position), "output" (arg = (hash, position)), "free".
    """
    rows_by_req = collections.defaultdict(list)
    arrivals = {}
    has_x = False
    times = []
    with open(path) as f:
        rows = csv.reader((line for line in f if not line.startswith("#")), delimiter="\t")
        next(rows)
        for seq, (t, ev, req, blk, pos, h, extra) in enumerate(rows):
            times.append(float(t))
            if req == "-":
                continue
            if ev == "W":
                arrivals.setdefault(req, seq)
            elif ev in ("Q", "H", "A", "C", "F", "D", "X"):
                has_x = has_x or ev == "X"
                rows_by_req[req].append((seq, ev, int(pos), h, extra))

    lives, actions = [], []
    first_life = {}
    problems = collections.Counter()
    for req, evs in rows_by_req.items():
        # split into lives: a life ends at its X line (v2 logs) or else with
        # its run of F events
        groups, cur = [], []
        for i, e in enumerate(evs):
            if has_x:
                if e[1] == "F":
                    continue
                cur.append(e)
                if e[1] == "X":
                    if any(x[1] in "QD" for x in cur):
                        groups.append(cur)
                    else:
                        problems["released_before_admission"] += 1
                    cur = []
                continue
            cur.append(e)
            if e[1] == "F" and (i + 1 == len(evs) or evs[i + 1][1] != "F"):
                groups.append(cur)
                cur = []
        if cur:
            problems["life_without_free"] += 1  # still running when the log ended
            groups.append(cur)
        # Hashes this request's lives saw at each position (H and C lines). A life preempted in
        # the middle of its prefill (chunked prefill under load) never computed the rest of its
        # prompt, but vLLM looked it up and counted it with the full chain of hashes: take the
        # missing ones from the request's other lives.
        known = {}
        for g in groups:
            for _, ev, pos, h, _ in g:
                if ev in ("H", "C") and pos >= 0:
                    known.setdefault(pos, h)
        for g in groups:
            q = [e for e in g if e[1] == "Q"]
            if len(q) != 1:
                problems["life_without_one_Q"] += 1
                continue
            n, hit, pre = (int(x) for x in q[0][4].split(","))
            npb = n // block_size
            chain = [None] * npb
            prompt_c, outputs, a_seqs = [], [], []
            n_h = 0
            for seq, ev, pos, h, _ in g:
                if ev == "H":
                    n_h += 1
                    if pos < npb:
                        chain[pos] = h
                elif ev == "C":
                    if pos < npb:
                        chain[pos] = h
                        prompt_c.append((seq, pos))
                    else:
                        outputs.append((seq, h, pos))
                elif ev == "A":
                    a_seqs.append(seq)
            if None in chain:
                problems["chain_filled_from_other_lives"] += 1
                chain = [known.get(i) if h is None else h for i, h in enumerate(chain)]
            if None in chain:  # never computed in any life: keep the known prefix
                problems["incomplete_chain"] += 1
                chain = chain[:chain.index(None)]
            if n_h * block_size != hit:
                problems["hit_count_mismatch"] += 1
            li = len(lives)
            lives.append(Life(req, n, pre, hit, chain, n_h, block_size,
                              {pos: seq for seq, pos in prompt_c}, has_x))
            first_life.setdefault(req, li)
            d = [e[0] for e in g if e[1] == "D"]
            actions.append((d[0] if d else g[0][0], "admit", li, None))
            # The first len(prompt_c) allocations hold the full prompt blocks that
            # missed (allocated in position order, before the partial last block);
            # the rest are extra blocks. Replay each at its allocation line.
            m = len(prompt_c)
            if len(a_seqs) < m:
                problems["fewer_allocations_than_prompt_misses"] += 1
                lives.pop()
                actions.pop()
                continue
            for seq, (_, pos) in zip(a_seqs[:m], sorted(prompt_c, key=lambda x: x[1])):
                actions.append((seq, "prompt", li, pos))
            if has_x:
                # vLLM hands out all of an admission's blocks first, then registers
                # the full ones (C lines); policies with a ghost list see that order
                for seq, pos in prompt_c:
                    actions.append((seq, "preg", li, pos))
            for seq in a_seqs[m:]:
                actions.append((seq, "extra", li, None))
            for seq, h, pos in outputs:
                actions.append((seq, "output", li, (h, pos)))
            first_f = next((e[0] for e in g if e[1] in "FX"), None)
            if first_f is not None:
                actions.append((first_f, "free", li, None))
    for req, seq in arrivals.items():
        if req in first_life:
            actions.append((seq, "arrive", first_life[req], None))
    # same seq: an admission's own allocations come after it, frees after both
    order = {"arrive": 0, "admit": 0, "prompt": 1, "extra": 2, "preg": 3, "output": 3, "free": 4}
    actions.sort(key=lambda a: (a[0], order[a[1]]))
    if with_times:
        return lives, actions, problems, times
    return lives, actions, problems
