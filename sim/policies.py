"""Eviction policies for the simulator.

A policy only orders the free blocks (ref_cnt == 0); blocks in use are never
in it, exactly as in vLLM. The simulator calls:

    init(blocks)        all blocks, empty, at start (in id order)
    remove(block)       a free cached block was hit and leaves the free set
    pop()               choose the block to reuse for new data (the victim)
    append_n(blocks)    freed blocks that hold a cached hash, in vLLM's order
    prepend_n(blocks)   freed blocks without a hash (reused first by every policy)
    on_hit(block)       a block was hit (whether it was free or in use)
    on_alloc(block)     a block was just handed out for new data
    __len__()           number of free blocks
"""
import collections


class LRU:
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

    def on_hit(self, b):
        pass

    def on_alloc(self, b):
        pass


POLICIES = {"lru": LRU}


def make(name, **kw):
    return POLICIES[name](**kw)
