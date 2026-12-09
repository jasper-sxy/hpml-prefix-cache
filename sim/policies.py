"""Eviction policies for the simulator.

A policy only orders the free blocks (ref_cnt == 0); blocks in use are never
in it, exactly as in vLLM. The simulator calls:

    attach(sim)         once; sim.now (current log line), sim.t (its time in s),
                        sim.hash[b], sim.pos[b], sim.table (hash -> blocks) are readable
    init(blocks)        all blocks, empty, at start (in id order)
    remove(block)       a free cached block was hit and leaves the free set
    pop()               choose the block to reuse for new data (the victim)
    append_n(blocks)    freed blocks that hold a cached hash, in vLLM's order
    prepend_n(blocks)   freed blocks without a hash (reused first by every policy)
    on_hit(block)       a block was hit (whether it was free or in use)
    on_alloc(block)     a block was just handed out for new data
    on_register(block)  a block just got its hash (sim.hash[block])
    on_admit(chain, k, kmax)  a request was admitted; chain[:k] hit, lookup
                        stopped at k, and positions >= kmax can never hit
    on_arrive(life)     the request of this (first) life arrived and is waiting
                        (only in logs that record arrivals, Phase 6 on)
    __len__()           number of free blocks
"""
import bisect
import collections
import heapq
import math
import random
import re

INF = float("inf")


class Policy:
    name = "base"

    def attach(self, sim):
        self.sim = sim

    def on_hit(self, b):
        pass

    def on_alloc(self, b):
        pass

    def on_register(self, b):
        pass

    def on_admit(self, chain, k, kmax):
        pass

    def on_arrive(self, li):
        pass


class LRU(Policy):
    """vLLM's native policy: one queue, pop from the head, append to the tail."""

    name = "lru"

    def init(self, blocks):
        self.q = collections.OrderedDict((b, None) for b in blocks)

    def __len__(self):
        return len(self.q)

    def remove(self, b):
        del self.q[b]

    def pop(self):
        return self.q.popitem(last=False)[0]

    def append_n(self, blocks):
        for b in blocks:
            self.q[b] = None

    def prepend_n(self, blocks):
        for b in reversed(blocks):  # keep the list's order at the head
            self.q[b] = None
            self.q.move_to_end(b, last=False)


class Belady(Policy):
    """Offline reference: evict the free block whose hash is needed furthest in
    the future (never needed = infinitely far). Ties go to the deeper block.

    "Needed" means a later admission whose prompt contains the hash at a
    position that can hit. Because every request that needs a block also needs
    all blocks before it, a parent is never needed later than its child, so
    this also evicts chain tails first. It knows the future admissions of the
    real run, so it is a reference ceiling, not a policy we could deploy.
    """

    name = "belady"

    def __init__(self, lives, actions):
        uses = collections.defaultdict(list)
        for seq, kind, li, _ in actions:
            if kind == "admit":
                life = lives[li]
                for h in life.chain[:min(life.max_hit_blocks, len(life.chain))]:
                    uses[h].append(seq)
        self.uses = uses  # hash -> sorted list of admission lines

    def init(self, blocks):
        self.empty = collections.deque(blocks)  # free blocks without a hash
        self.heap = []
        self.entry = {}  # free cached block -> its current heap entry id
        self.counter = 0

    def __len__(self):
        return len(self.empty) + len(self.entry)

    def _next_use(self, b):
        lst = self.uses.get(self.sim.hash[b])
        if not lst:
            return INF
        i = bisect.bisect_right(lst, self.sim.now)
        return lst[i] if i < len(lst) else INF

    def _push(self, b):
        self.counter += 1
        self.entry[b] = self.counter
        heapq.heappush(self.heap, (-self._next_use(b), -self.sim.pos[b], self.counter, b))

    def remove(self, b):
        del self.entry[b]  # its heap entry becomes stale

    def pop(self):
        if self.empty:
            return self.empty.popleft()
        while True:
            _, _, c, b = heapq.heappop(self.heap)
            if self.entry.get(b) == c:
                del self.entry[b]
                return b

    def append_n(self, blocks):
        for b in blocks:
            self._push(b)

    def prepend_n(self, blocks):
        for b in reversed(blocks):
            self.empty.appendleft(b)

    def on_admit(self, chain, k, kmax):
        # Cached blocks after the first miss were "needed" by this admission
        # but could not hit; their next use is now later, so recompute it.
        for h in chain[k + 1:kmax]:
            for b in self.sim.table.get(h, ()):
                if b in self.entry:
                    self._push(b)


class SLRU(Policy):
    """Segmented LRU (our first design, Phase 3 / midpoint).

    Free cached blocks live in one of two LRU queues:
      probation  blocks never hit since they were filled,
      protected  blocks hit at least once.
    A freed block goes to the tail of protected if it was hit, else of
    probation. Protected holds at most `frac` x (all blocks); when it is over,
    its oldest block is demoted to the tail of probation. Victims come from
    the empty blocks first, then the head of probation, then of protected.
    A block's hit count restarts when it is reused for new data.

    With ghost=True it also remembers the hashes of the last N evicted blocks
    (N = number of blocks); content that is computed again while its hash is
    still remembered counts as hit once, so it goes to protected when freed.
    This carries popularity beyond the ~2 s a block lives in the free queue.

    The cap is a fraction of all blocks, as in the planned vLLM patch
    (KV_SLRU_PROTECTED_FRAC). Under load many blocks are in use, so a large
    cap may never be reached; then hit blocks are simply evicted last.
    """

    def __init__(self, frac=0.5, ghost=False):
        self.frac = frac
        self.ghost_on = ghost
        self.name = f"slru{round(frac * 100)}" + ("g" if ghost else "")

    def init(self, blocks):
        self.cap = int(self.frac * len(blocks))
        self.empty = collections.OrderedDict((b, None) for b in blocks)
        self.prob = collections.OrderedDict()
        self.prot = collections.OrderedDict()
        self.hits = collections.Counter()
        self.where = {}
        self.stats = collections.Counter()  # where victims came from
        self.ghost = collections.OrderedDict()  # recently evicted hashes
        self.ghost_cap = len(blocks)

    def __len__(self):
        return len(self.empty) + len(self.prob) + len(self.prot)

    def remove(self, b):
        del self.where.pop(b)[b]

    def pop(self):
        for name, q in (("empty", self.empty), ("probation", self.prob), ("protected", self.prot)):
            if q:
                b = q.popitem(last=False)[0]
                self.where.pop(b, None)
                self.stats["victims_from_" + name] += 1
                h = self.sim.hash[b]
                if self.ghost_on and h is not None:
                    self.ghost[h] = None
                    if len(self.ghost) > self.ghost_cap:
                        self.ghost.popitem(last=False)
                return b
        raise IndexError("no free block")

    def append_n(self, blocks):
        for b in blocks:
            q = self.prot if self.hits[b] > 0 else self.prob
            q[b] = None
            self.where[b] = q
        while len(self.prot) > self.cap:
            b = self.prot.popitem(last=False)[0]
            self.stats["demotions"] += 1
            self.prob[b] = None
            self.where[b] = self.prob

    def prepend_n(self, blocks):
        for b in reversed(blocks):
            self.empty[b] = None
            self.empty.move_to_end(b, last=False)
            self.where[b] = self.empty

    def on_hit(self, b):
        self.hits[b] += 1

    def on_alloc(self, b):
        self.hits[b] = 0

    def on_register(self, b):
        # Ghost hit: this content was evicted recently and is needed again, so
        # treat it like a hit block (it goes to protected when freed).
        h = self.sim.hash[b]
        if self.ghost_on and h in self.ghost:
            del self.ghost[h]
            self.hits[b] += 1
            self.stats["ghost_hits"] += 1


class DecayedFrequency(Policy):
    """Evict the free block whose hash has the lowest decayed access count.

    Every time a hash is needed (each prompt block an admission asks for, hit
    or not, and each newly registered hash seen for the first time) its count
    becomes f * exp(-lam * dt) + 1, dt = seconds since its last access.
    Counts are kept for all hashes, including evicted ones, so popularity
    survives eviction. half_life = ln 2 / lam; half_life=None means no decay
    (LFU over the whole history).

    Comparing f * exp(-lam * (now - t_last)) across blocks is the same as
    comparing log f + lam * t_last, which does not change with time, so a
    heap works. A parent is needed whenever its child is, so at admissions
    it gets every bump its child gets; ties go to the deeper block.

    The exception is a hash counted for the first time when it is registered
    (decode blocks, and the last prompt block when the prompt is a multiple of
    the block size): that bump comes later than its parent's, so the child can
    outrank its parent, the parent goes first and the child is left as an
    orphan that no lookup can reach (Phase 6.4). inherit=True (name suffix
    "i") starts such a hash from its parent's time instead, with count 1, so a
    child never outranks its parent and chains are evicted tail first.
    """

    def __init__(self, half_life=None, inherit=False):
        self.lam = 0.0 if half_life is None else math.log(2) / half_life
        self.inherit = inherit
        self.name = ("lfu" if half_life is None else f"df{half_life:g}") + ("i" if inherit else "")

    def init(self, blocks):
        self.empty = collections.deque(blocks)
        self.f = {}       # hash -> (count at t_last, t_last)
        self.heap = []
        self.entry = {}   # free cached block -> current heap entry id
        self.counter = 0

    def __len__(self):
        return len(self.empty) + len(self.entry)

    def _bump(self, h):
        t = self.sim.t
        c, t0 = self.f.get(h, (0.0, t))
        self.f[h] = (c * math.exp(-self.lam * (t - t0)) + 1.0, t)

    def _key(self, h):
        c, t0 = self.f.get(h, (1.0, self.sim.t))
        return math.log(c) + self.lam * t0

    def _push(self, b):
        self.counter += 1
        self.entry[b] = self.counter
        heapq.heappush(self.heap, (self._key(self.sim.hash[b]), -self.sim.pos[b], self.counter, b))

    def remove(self, b):
        del self.entry[b]

    def pop(self):
        if self.empty:
            return self.empty.popleft()
        while True:
            _, _, c, b = heapq.heappop(self.heap)
            if self.entry.get(b) == c:
                del self.entry[b]
                return b

    def append_n(self, blocks):
        for b in blocks:
            self._push(b)

    def prepend_n(self, blocks):
        for b in reversed(blocks):
            self.empty.appendleft(b)

    def on_admit(self, chain, k, kmax):
        for h in chain[:kmax]:
            self._bump(h)
            for b in self.sim.table.get(h, ()):
                if b in self.entry:  # still free (lookup stopped earlier): re-rank
                    self._push(b)

    def on_register(self, b):
        h = self.sim.hash[b]
        if h not in self.f:  # e.g. decode blocks; prompt blocks were counted at admission
            parent = getattr(self.sim, "cur_parent", None)
            if self.inherit and parent in self.f:
                self.f[h] = (1.0, self.f[parent][1])  # never above its parent
            else:
                self._bump(h)


class LookaheadDF(DecayedFrequency):
    """Decayed frequency that also protects blocks needed by requests it can
    already see coming. A free block whose hash such a request needs is
    evicted only after every unprotected free block; within each group the
    decayed-frequency order applies. Each request's protection starts when it
    becomes visible and ends when it is admitted. Three sources:

      mode="queue"    requests that have arrived but are not admitted yet
                      (vLLM knows their hashes from arrival on: deployable).
      mode="horizon"  oracle: every admission in the next H seconds (what H
                      seconds of perfect advance notice would be worth).
      mode="hint"     realistic application hints: H seconds before a request
                      is sent, the application names k candidate documents
                      (the one it will use plus k - 1 it will not, like the
                      shortlist before reranking); only a fraction `coverage`
                      of requests sends hints. Hints cover document prefixes.
    queue and hint need arrival times from sim/align.py.
    """

    def __init__(self, half_life, lives, actions, ctx=None, mode="queue", horizon=0.0,
                 k=1, coverage=1.0, seed=0, inherit=False):
        super().__init__(half_life, inherit)
        self.mode, self.horizon = mode, horizon
        if mode == "queue":
            self.name = f"df{half_life:g}q"
        elif mode == "horizon":
            self.name = f"df{half_life:g}la{horizon:g}"
        else:
            self.name = f"df{half_life:g}h{horizon:g}k{k}" + ("" if coverage >= 1 else f"p{round(coverage * 100)}")
        self.lives, self.actions, self.ctx = lives, actions, ctx
        self.k, self.coverage, self.seed = k, coverage, seed

    def init(self, blocks):
        super().init(blocks)
        self.pending = collections.Counter()  # hash -> visible requests that need it
        self.active = {}                       # life -> hashes it is protecting
        self.order = None
        self.ptr = 0
        self.stats = collections.Counter()

    def _full(self, life):
        return life.chain[:min(life.max_hit_blocks, len(life.chain))]

    def _prepare(self):
        lives, ctx, times = self.lives, self.ctx, self.sim.times
        rows = []
        if self.mode == "hint":
            rng = random.Random(self.seed)
            arrival, row = ctx["arrival"], ctx["row"]
            firsts = [li for seq, kind, li, _ in self.actions
                      if kind == "admit" and not lives[li].preempted and li in row]

            def doc_prefix(li):
                n = row[li].get("prefix_len") or 0
                return lives[li].chain[:max(0, min(n // 16, len(lives[li].chain)))]

            for li in firsts:
                if rng.random() >= self.coverage:
                    continue
                hashes = list(doc_prefix(li))
                doc = row[li].get("doc_id")
                tries = 0
                decoys = 0
                while decoys < self.k - 1 and tries < 20 * self.k:
                    tries += 1
                    other = rng.choice(firsts)  # popularity-weighted: a random request's document
                    if row[other].get("doc_id") == doc:
                        continue
                    hashes += doc_prefix(other)
                    decoys += 1
                rows.append((arrival[li] - self.horizon, li, list(dict.fromkeys(hashes))))
        else:
            for seq, kind, li, _ in self.actions:
                if kind != "admit":
                    continue
                if self.mode == "queue":
                    if ctx is None or li not in ctx["arrival"]:
                        continue
                    st = ctx["arrival"][li]
                else:
                    admit_t = times[seq] if times is not None else float(seq)
                    st = admit_t - self.horizon
                rows.append((st, li, list(dict.fromkeys(self._full(lives[li])))))
        rows.sort(key=lambda r: r[0])
        self.order = rows

    def _advance(self):
        if self.order is None:
            self._prepare()
        t = self.sim.t
        while self.ptr < len(self.order) and self.order[self.ptr][0] <= t:
            _, li, hashes = self.order[self.ptr]
            self.ptr += 1
            if li in self.active:
                continue
            self.active[li] = hashes
            self.stats["hinted_requests"] += 1
            for h in hashes:
                self.pending[h] += 1
                if self.pending[h] == 1:
                    for b in self.sim.table.get(h, ()):
                        if b in self.entry:
                            self._push(b)

    def _push(self, b):
        self.counter += 1
        self.entry[b] = self.counter
        h = self.sim.hash[b]
        prot = 1 if self.pending.get(h, 0) > 0 else 0
        heapq.heappush(self.heap, (prot, self._key(h), -self.sim.pos[b], self.counter, b))

    def pop(self):
        if self.empty:
            return self.empty.popleft()
        self._advance()
        while True:
            prot, _, _, c, b = heapq.heappop(self.heap)
            if self.entry.get(b) == c:
                del self.entry[b]
                if prot:
                    self.stats["victims_protected"] += 1
                return b

    def append_n(self, blocks):
        self._advance()
        super().append_n(blocks)

    def on_admit(self, chain, k, kmax):
        self._advance()
        released = []
        for h in self.active.pop(getattr(self.sim, "cur_life", None), ()):
            self.pending[h] -= 1
            if self.pending[h] == 0:
                del self.pending[h]
                released.append(h)
        super().on_admit(chain, k, kmax)
        for h in released:  # no longer protected: re-rank the free blocks holding them
            for b in self.sim.table.get(h, ()):
                if b in self.entry:
                    self._push(b)


class QueueDF(DecayedFrequency):
    """Decayed frequency with queue protection, driven by the arrivals the log
    records (Phase 6 logs): the same rule as LookaheadDF(mode="queue"), but a
    request's protection starts exactly at its arrival line and ends at its
    admission, as in our vLLM implementation (vllm/v1/core/evict_policy.py).
    A replay of a run made with that implementation must match it exactly.
    """

    def __init__(self, half_life, lives, inherit=False):
        super().__init__(half_life, inherit)
        self.name = ("lfu" if half_life is None else f"df{half_life:g}") + "q" + ("i" if inherit else "")
        self.lives = lives

    def init(self, blocks):
        super().init(blocks)
        self.pending = {}   # hash -> waiting requests that need it
        self.active = {}    # life -> its hashes
        self.stats = collections.Counter()

    def _repush(self, h):
        for b in self.sim.table.get(h, ()):
            if b in self.entry:
                self._push(b)

    def _push(self, b):
        self.counter += 1
        self.entry[b] = self.counter
        h = self.sim.hash[b]
        prot = 1 if self.pending.get(h) else 0
        heapq.heappush(self.heap, (prot, self._key(h), -self.sim.pos[b], self.counter, b))

    def pop(self):
        if self.empty:
            return self.empty.popleft()
        while True:
            prot, _, _, c, b = heapq.heappop(self.heap)
            if self.entry.get(b) == c:
                del self.entry[b]
                if prot:
                    self.stats["victims_protected"] += 1
                return b

    def on_arrive(self, li):
        if li in self.active:
            return
        life = self.lives[li]
        hashes = list(dict.fromkeys(life.chain[:min(life.max_hit_blocks, len(life.chain))]))
        self.active[li] = hashes
        self.stats["arrivals"] += 1
        for h in hashes:
            self.pending[h] = self.pending.get(h, 0) + 1
            if self.pending[h] == 1:
                self._repush(h)

    def on_admit(self, chain, k, kmax):
        released = []
        for h in self.active.pop(getattr(self.sim, "cur_life", None), ()):
            self.pending[h] -= 1
            if self.pending[h] == 0:
                del self.pending[h]
                released.append(h)
        super().on_admit(chain, k, kmax)
        for h in released:
            self._repush(h)


class S3FIFO(Policy):
    """S3-FIFO (Yang et al., SOSP'23), adapted to a free-block pool.

    Queues: small S (10% of all blocks), main M, and a ghost list G of hashes
    recently evicted from S (as many as there are blocks). Each block has a
    hit counter capped at 3.
      - A newly filled block goes to S, or to M if its hash is in G.
      - Victim: from S if S holds >= 10% of the blocks (or M is empty), else M.
      - Evicting from S: the oldest block moves to M if it was hit at least
        `threshold` times, otherwise it is evicted and its hash goes to G.
      - Evicting from M: the oldest block with hits > 0 gets one more round
        (moved to the newest end, hits - 1); the first with 0 is evicted.
    Adaptation: blocks in use are not in any queue (as for every policy here).
    A block that leaves the free pool on a hit returns, when freed, to the
    newest end of the queue it belonged to. The paper moves S blocks to M after
    more than one access (threshold 2, "s3fifo2"); "s3fifo" uses one hit, the
    same signal as our segmented LRU.
    """

    def __init__(self, threshold=1):
        self.threshold = threshold
        self.name = "s3fifo" if threshold == 1 else f"s3fifo{threshold}"

    def init(self, blocks):
        self.small_cap = max(1, int(0.1 * len(blocks)))
        self.empty = collections.OrderedDict((b, None) for b in blocks)
        self.S = collections.OrderedDict()
        self.M = collections.OrderedDict()
        self.where = {}
        self.main = set()                    # blocks that belong to M
        self.freq = collections.Counter()
        self.ghost = collections.OrderedDict()
        self.ghost_cap = len(blocks)
        self.stats = collections.Counter()

    def __len__(self):
        return len(self.empty) + len(self.S) + len(self.M)

    def remove(self, b):
        del self.where.pop(b)[b]

    def _evict_small(self):
        while self.S:
            b = self.S.popitem(last=False)[0]
            if self.freq[b] >= self.threshold:
                self.M[b] = None
                self.where[b] = self.M
                self.main.add(b)
                self.stats["moved_to_main"] += 1
                continue
            del self.where[b]
            h = self.sim.hash[b]
            if h is not None:
                self.ghost[h] = None
                if len(self.ghost) > self.ghost_cap:
                    self.ghost.popitem(last=False)
            self.stats["victims_from_small"] += 1
            return b
        return None

    def _evict_main(self):
        while self.M:
            b = next(iter(self.M))
            if self.freq[b] > 0:
                self.freq[b] -= 1
                self.M.move_to_end(b)
                continue
            del self.M[b]
            del self.where[b]
            self.main.discard(b)
            self.stats["victims_from_main"] += 1
            return b
        return None

    def pop(self):
        if self.empty:
            b = self.empty.popitem(last=False)[0]
            self.where.pop(b, None)
            return b
        b = None
        if len(self.S) >= self.small_cap or not self.M:
            b = self._evict_small()
        if b is None:
            b = self._evict_main()
        if b is None:
            b = self._evict_small()
        return b

    def append_n(self, blocks):
        for b in blocks:
            q = self.M if b in self.main else self.S
            q[b] = None
            self.where[b] = q

    def prepend_n(self, blocks):
        for b in reversed(blocks):
            self.empty[b] = None
            self.empty.move_to_end(b, last=False)
            self.where[b] = self.empty

    def on_hit(self, b):
        self.freq[b] = min(3, self.freq[b] + 1)

    def on_alloc(self, b):
        self.freq[b] = 0
        self.main.discard(b)

    def on_register(self, b):
        h = self.sim.hash[b]
        if h in self.ghost:
            del self.ghost[h]
            self.main.add(b)
            self.stats["ghost_hits"] += 1


class OraclePopularity(Policy):
    """Reference for the gap analysis: knows the true popularity, not the timing.

    Score of a hash = how many admissions in the current popularity regime
    (the whole run for stable traces, each phase for drift traces) need it.
    Evicts the lowest score first (ties: deeper block, then older). It knows
    exactly how popular every prefix is in this regime, including that
    one-off content is never needed again, but not when the next request
    comes. So:
      decayed frequency -> oracle_pop   = loss from estimating popularity
      oracle_pop        -> belady       = loss from not knowing the timing
    """

    name = "oracle_pop"

    def __init__(self, lives, actions, ctx):
        regime_at, arrival = ctx["regime_at"], ctx["arrival"]
        self.regime_at = regime_at
        counts = collections.Counter()
        for seq, kind, li, _ in actions:
            if kind == "admit" and li in arrival:
                life = lives[li]
                reg = regime_at(arrival[li])
                for h in life.chain[:min(life.max_hit_blocks, len(life.chain))]:
                    counts[(reg, h)] += 1
        self.counts = counts

    def init(self, blocks):
        self.empty = collections.deque(blocks)
        self.heap = []
        self.entry = {}
        self.counter = 0
        self.regime = None

    def __len__(self):
        return len(self.empty) + len(self.entry)

    def _push(self, b):
        self.counter += 1
        self.entry[b] = self.counter
        score = self.counts.get((self.regime, self.sim.hash[b]), 0)
        heapq.heappush(self.heap, (score, -self.sim.pos[b], self.counter, b))

    def _check_regime(self):
        reg = self.regime_at(self.sim.t)
        if reg != self.regime:  # popularity changed: re-rank every free block
            self.regime = reg
            blocks = list(self.entry)
            self.heap, self.entry = [], {}
            for b in blocks:
                self._push(b)

    def remove(self, b):
        del self.entry[b]

    def pop(self):
        if self.empty:
            return self.empty.popleft()
        self._check_regime()
        while True:
            _, _, c, b = heapq.heappop(self.heap)
            if self.entry.get(b) == c:
                del self.entry[b]
                return b

    def append_n(self, blocks):
        self._check_regime()
        for b in blocks:
            self._push(b)

    def prepend_n(self, blocks):
        for b in reversed(blocks):
            self.empty.appendleft(b)


POLICIES = {
    "lru": LRU,
    "belady": Belady,
    "oracle_pop": OraclePopularity,
    "slru25": lambda: SLRU(0.25),
    "slru50": lambda: SLRU(0.50),
    "slru75": lambda: SLRU(0.75),
    "slru50g": lambda: SLRU(0.50, ghost=True),
    "slru75g": lambda: SLRU(0.75, ghost=True),
    "s3fifo": lambda: S3FIFO(1),
    "s3fifo2": lambda: S3FIFO(2),
    "lfu": lambda: DecayedFrequency(None),
    "df2": lambda: DecayedFrequency(2),
    "df10": lambda: DecayedFrequency(10),
    "df60": lambda: DecayedFrequency(60),
}
NEEDS_FUTURE = {"belady"}
NEEDS_ALIGN = {"oracle_pop"}  # need sim/align.py's match of admissions to sent requests


def has_arrivals(actions):
    return actions is not None and any(a[1] == "arrive" for a in actions)


def needs_align(name, actions=None):
    """Whether `name` needs sim/align.py's context. Queue protection (dfNNq,
    lfuq) does not when the log itself records arrivals (Phase 6 logs)."""
    if re.fullmatch(r"(?:df\d+(?:\.\d+)?|lfu)qi?", name):
        return not has_arrivals(actions)
    return (name in NEEDS_ALIGN
            or re.fullmatch(r"df\d+(?:\.\d+)?h\d+(?:\.\d+)?k\d+(p\d+)?", name) is not None)


def make(name, lives=None, actions=None, ctx=None, **kw):
    """Build a policy by name; besides POLICIES, accepts slruNN (protected
    share NN%, e.g. slru60), slruNNg (with ghost list) and dfNN (decayed
    frequency with half-life NN seconds, e.g. df30)."""
    if name in NEEDS_ALIGN:
        if ctx is None:
            raise ValueError(f"{name} needs the alignment context (sim/align.py)")
        return POLICIES[name](lives, actions, ctx, **kw)
    if name in NEEDS_FUTURE:
        return POLICIES[name](lives, actions, **kw)
    if name in POLICIES:
        return POLICIES[name](**kw)
    m = re.fullmatch(r"slru(\d+)(g?)", name)
    if m:
        return SLRU(int(m.group(1)) / 100, ghost=bool(m.group(2)))
    m = re.fullmatch(r"df(\d+(?:\.\d+)?)(i?)", name)
    if m:
        return DecayedFrequency(float(m.group(1)), inherit=bool(m.group(2)))
    if name == "lfui":
        return DecayedFrequency(None, inherit=True)
    m = re.fullmatch(r"lfuq(i?)", name)
    if m:
        if not has_arrivals(actions):
            raise ValueError(f"{name} needs a log that records arrivals (Phase 6)")
        return QueueDF(None, lives, inherit=bool(m.group(1)))
    m = re.fullmatch(r"df(\d+(?:\.\d+)?)q(i?)", name)
    if m and has_arrivals(actions):
        return QueueDF(float(m.group(1)), lives, inherit=bool(m.group(2)))
    if m:
        if ctx is None:
            raise ValueError(f"{name} needs the alignment context (sim/align.py)")
        return LookaheadDF(float(m.group(1)), lives, actions, ctx=ctx, mode="queue",
                           inherit=bool(m.group(2)))
    m = re.fullmatch(r"df(\d+(?:\.\d+)?)la(\d+(?:\.\d+)?)", name)
    if m:
        return LookaheadDF(float(m.group(1)), lives, actions, mode="horizon", horizon=float(m.group(2)))
    m = re.fullmatch(r"df(\d+(?:\.\d+)?)h(\d+(?:\.\d+)?)k(\d+)(?:p(\d+))?", name)
    if m:
        if ctx is None:
            raise ValueError(f"{name} needs the alignment context (sim/align.py)")
        cov = int(m.group(4)) / 100 if m.group(4) else 1.0
        return LookaheadDF(float(m.group(1)), lives, actions, ctx=ctx, mode="hint",
                           horizon=float(m.group(2)), k=int(m.group(3)), coverage=cov)
    raise KeyError(name)
