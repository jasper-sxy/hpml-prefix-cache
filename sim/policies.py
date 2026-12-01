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
    __len__()           number of free blocks
"""
import bisect
import collections
import heapq
import math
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
    heap works. A parent is needed whenever its child is, so its count is
    never lower: chain tails go first; ties go to the deeper block.
    """

    def __init__(self, half_life=None):
        self.lam = 0.0 if half_life is None else math.log(2) / half_life
        self.name = "lfu" if half_life is None else f"df{half_life:g}"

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
            self._bump(h)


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


POLICIES = {
    "lru": LRU,
    "belady": Belady,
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


def make(name, lives=None, actions=None, **kw):
    """Build a policy by name; besides POLICIES, accepts slruNN (protected
    share NN%, e.g. slru60), slruNNg (with ghost list) and dfNN (decayed
    frequency with half-life NN seconds, e.g. df30)."""
    if name in NEEDS_FUTURE:
        return POLICIES[name](lives, actions, **kw)
    if name in POLICIES:
        return POLICIES[name](**kw)
    m = re.fullmatch(r"slru(\d+)(g?)", name)
    if m:
        return SLRU(int(m.group(1)) / 100, ghost=bool(m.group(2)))
    m = re.fullmatch(r"df(\d+(?:\.\d+)?)", name)
    if m:
        return DecayedFrequency(float(m.group(1)))
    raise KeyError(name)
