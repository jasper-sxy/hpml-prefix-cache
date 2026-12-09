# How vLLM evicts prefix-cache blocks (v1 engine)

Notes from Phase 4.1. Code refers to our fork `jasper-sxy/vllm`, branch
`prefix-evict` (base commit `4ba787e`, v0.33.0), under `vllm/v1/core/`.
Line numbers are for the unpatched fork.

## The short version

- A KV block holds 16 tokens. A **full** block gets a hash that covers its own
  tokens *and every block before it* (chained hash), so a hash identifies a
  whole prefix, not just 16 tokens.
- A block is in exactly one of three states:

      [free, no hash] --get_new_blocks--> [in use, ref_cnt>0] --free_blocks--> [free, still hashed]
            ^                                    ^                                   |
            |                                    +------------- touch (hit) ---------+
            +---------- popped from the queue head and overwritten (= eviction) -----+

- Free blocks live in one doubly linked list, `FreeKVCacheBlockQueue`.
  Allocation pops from the **head**; a freed hashed block goes to the **tail**.
  That ordering *is* the LRU policy. There is no separate eviction routine.
- Eviction is **lazy**: a hash is only dropped when its block is popped from
  the head to hold new data (`_maybe_evict_cached_block`).
- A block with `ref_cnt > 0` is not in the free queue, so it can never be
  evicted.

## The five steps in the life of a block

| # | When | Function (file:line) | What happens |
|---|---|---|---|
| 1 | A request arrives | `KVCacheManager.get_computed_blocks` (kv_cache_manager.py:266) → `FullAttentionManager.find_longest_cache_hit` (single_type_kv_cache_manager.py:743) | Walk the request's block hashes from the first one and look each up in the hash map (`BlockPool.get_cached_block`, block_pool.py:202). **Stop at the first miss**: because hashes are chained, nothing after a miss can hit. |
| 2 | The request is admitted | `BlockPool.touch` (block_pool.py:792), called from single_type_kv_cache_manager.py:305 | For every hit block: if `ref_cnt == 0`, unlink it from the middle of the free queue; then `ref_cnt += 1`. |
| 3 | Tokens that missed need space | `BlockPool.get_new_blocks` (block_pool.py:706) | `popleft_n(n)` from the queue head. Each popped block goes through `_maybe_evict_cached_block` (block_pool.py:769): if it still carries a hash, the hash is removed from the map. **This is the eviction.** |
| 4 | A block fills up | `BlockPool.cache_full_blocks` (block_pool.py:230) | The full block's hash is inserted into the map; from now on other requests can hit it. A partially filled last block is never registered. |
| 5 | The request finishes | `KVCacheManager.free` (kv_cache_manager.py:629) → `free_blocks(reversed(...))` (single_type_kv_cache_manager.py:599) → `BlockPool.free_blocks` (block_pool.py:816) | `ref_cnt -= 1`. Blocks that reach 0 go back to the queue: hashed blocks are **appended to the tail** (kept longest), unhashed ones are **prepended to the head** (reused first). |

The scheduler calls into this through `scheduler.py`: lookup at line 674,
`allocate_slots` at 914 / 1435, and `free` at 3089. Hit statistics for
`/metrics` are recorded at admission (`record_prefix_cache_stats`, called near
scheduler.py:1510), so a lookup for a request that then has to wait is not
counted twice.

## Why blocks are freed in reverse order

A request's blocks are freed last-to-first, so the **last** block of a prompt
lands closest to the head and is evicted first, and the **first** block is
evicted last. Because a lookup stops at the first miss, this is the only order
that keeps partial hits useful: when memory runs short we lose the tail of a
document and still hit its beginning. With forward order the first block
would go first, and one missing block 0 would make every later block of that
document unreachable even though it is still in memory.

This is also why we see partial hits in our Phase 3 runs: popular documents
often keep their first blocks while their tails get evicted.

## Worked example: `test_evict`

`tests/v1/core/test_prefix_caching.py:2890`, run with

    python -m pytest -q tests/v1/core/test_prefix_caching.py -k test_evict -v

11 blocks in total; block 0 is a reserved null block, so 1-10 are usable.

| Step | Free queue (head → tail) | Notes |
|---|---|---|
| start | 1 2 3 4 5 6 7 8 9 10 | |
| req0 (87 tokens) allocates 6 blocks | 7 8 9 10 | blocks 1-5 full (hashed), block 6 partial |
| req1 (48 tokens) allocates 3 blocks | 10 | blocks 7-9 full |
| free req0 | 6 10 5 4 3 2 1 | 6 has no hash → head; 5…1 appended in reverse |
| free req1 | 6 10 5 4 3 2 1 9 8 7 | |
| req2 (35 tokens) hits 1, 2; needs 1 new | 10 5 4 3 9 8 7 | 1, 2 unlinked by `touch`; block 6 popped from the head |

Follow-up questions (answers checked by `tests/v1/core/test_kv_event_log.py`):

1. *A new request needs 3 new blocks after req2. Which does it get, and whose
   cache is lost?* It gets 10, 5, 4. Block 10 was never hashed, so nothing is
   lost there; blocks 5 and 4 held positions 4 and 3 of req0's prompt, and
   their hashes are evicted. req0's prefix is now hittable only up to block 3.
2. *Why reverse order?* See the section above: it evicts tails first, so the
   surviving part of a prefix is always a hittable beginning.
3. *Can a block with `ref_cnt = 1` be evicted?* No. Only blocks in the free
   queue can be popped, and a block is only in the queue when `ref_cnt == 0`.

## What this means for our project

- **The policy is one data structure.** Replacing LRU means replacing
  `FreeKVCacheBlockQueue` (or the order blocks go into it). The segmented LRU
  planned for Phase 6 swaps the single list for two (probation / protected)
  and keeps the same interface: `popleft_n`, `remove`, `append_n`,
  `prepend_n`.
- **Hit information is available where we need it.** `touch` sees every hit,
  so a per-block hit counter can be updated there; `get_new_blocks` sees every
  reuse, so it can reset that counter.
- **Running requests are protected for free.** Any policy only chooses among
  blocks with `ref_cnt == 0`, so a new policy cannot break a request that is
  in progress.
- **The event log (Phase 4.2) hooks into these same functions:**
  `get_new_blocks` (A), `_maybe_evict_cached_block` (E), `cache_full_blocks`
  (C), `touch` (H), `free_blocks` (F), plus the admission statistics (Q).

## Phase 6: the eviction-policy interface in our fork

`vllm/v1/core/evict_policy.py` lets an environment variable choose what orders
the free blocks of the GPU pool:

| `KV_EVICT_POLICY` | What orders the free blocks |
|---|---|
| unset or `lru` | the original `FreeKVCacheBlockQueue`, untouched; no hook is called |
| `lru_iface` | LRU rewritten on the interface (must match `lru` exactly; used for tests and to measure the interface's own cost) |
| `df` | decayed frequency (LRFU) with queue protection, our method; `KV_EVICT_HALF_LIFE` (default 30 s, `inf` = LFU), `KV_EVICT_QUEUE_PROTECT` (default 1) and `KV_EVICT_DF_INHERIT` (default 1 since Phase 6.4b: a hash first counted at registration starts from its parent's time, so a child never outranks its parent; 0 = the Phase 6.2 rule) |
| `slru` | segmented LRU, our midterm design; `KV_EVICT_SLRU_FRAC` (protected share of the usable blocks, default 0.75) |
| `s3fifo` | S3-FIFO (SOSP'23) adapted to the free-block pool; `KV_EVICT_S3FIFO_THRESHOLD` (hits to move to main, default 1) |

A policy object takes the queue's place in `BlockPool` and offers the same
methods (`popleft_n`, `remove`, `append_n`, `prepend_n`, `num_free_blocks`,
`get_all_free_blocks`). It also receives hooks, all skipped when the policy is
native LRU:

| Hook | Called from | When |
|---|---|---|
| `on_hit(block)` | `BlockPool.touch` | a cached block was hit (free or in use) |
| `on_alloc(block)` | `BlockPool.get_new_blocks` | a block was reused for new data (its old hash is gone) |
| `on_register(block, now)` | `BlockPool.cache_full_blocks` | a block got its hash |
| `on_admit(request, hit_tokens, now)` | `KVCacheManager.allocate_slots` | a waiting or preempted request is admitted (after the capacity check, before its hits are touched) |
| `on_arrive(request)` | `Scheduler.add_request` | a new request starts waiting |
| `on_leave(request)` | `KVCacheManager.free` / `pop_blocks_for_free` | the request is done or aborted |
| `on_reset()` | `BlockPool.reset_prefix_cache` | the whole cache was cleared |

These are the same points the simulator's policies see (`sim/policies.py`), so
each policy can be ported line by line and checked block by block against the
simulator. Only the GPU pool uses a policy; CPU pools (KV offloading) keep the
queue, and offloading is not supported with a non-LRU policy.

`now` is the policy's clock. With the event log on it is the log's own clock (rounded to
1 µs as written), and the log gets a `D` line at each admission and a `W` line at each
arrival, so `sim/parity.py` can replay a run with the same policy and must find the same hit
for every admission.

