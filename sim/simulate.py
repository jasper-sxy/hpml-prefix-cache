"""Offline prefix-cache simulator (Phase 5).

Replays the request timeline of a Phase 4 event log with a chosen eviction
policy and the same rules as vLLM's block pool:

  - a lookup walks the prompt's block hashes from the first one and stops at
    the first miss; at most (n_tokens - 1) // 16 blocks can hit;
  - hit blocks are taken out of the free set (ref_cnt += 1) and cannot be evicted;
  - new data takes a block chosen by the policy; if that block still holds a
    hash, the hash is evicted;
  - full blocks are registered (hash -> block) when allocated;
  - a finished request frees its blocks last-to-first; blocks with a hash go
    to the policy (append_n), blocks without one to the front (prepend_n).

Admission and release times come from the real run, so with LRU the replay
should reproduce vLLM's hits; other policies change hits but not timing.

    python sim/simulate.py results/raw/phase4_eventlog_b1600/stable_lru_r12_log_*/kv_events.tsv
"""
import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align as alignmod  # noqa: E402
import logtrace  # noqa: E402
import policies  # noqa: E402


class Simulator:
    def __init__(self, num_gpu_blocks, policy, block_size=16):
        self.bs = block_size
        self.policy = policy
        self.n = num_gpu_blocks - 1          # block 0 is vLLM's reserved null block
        self.hash = [None] * (self.n + 1)
        self.pos = [-1] * (self.n + 1)      # chain position of the cached hash
        self.now = -1                        # line number of the action being replayed
        self.t = 0.0                         # its time in seconds (line number if no times)
        self.times = None                    # log time of every line (set by run)
        self.ref = [0] * (self.n + 1)
        self.table = {}                      # hash -> {block: None}, insertion order
        policy.attach(self)
        policy.init(list(range(1, self.n + 1)))
        self.stats = collections.Counter()

    # --- block pool primitives -------------------------------------------------
    def _alloc(self):
        if len(self.policy) == 0:
            # vLLM would have delayed the request; we keep going and count it
            self.stats["overflow_blocks"] += 1
            self.hash.append(None)
            self.pos.append(-1)
            self.ref.append(0)
            b = len(self.hash) - 1
        else:
            b = self.policy.pop()
            h = self.hash[b]
            if h is not None:
                holders = self.table[h]
                del holders[b]
                if not holders:
                    del self.table[h]
                self.hash[b] = None
                self.pos[b] = -1
                self.stats["evictions"] += 1
        self.ref[b] = 1
        self.policy.on_alloc(b)
        return b

    def _register(self, b, h, pos, parent=None):
        self.hash[b] = h
        self.pos[b] = pos
        self.table.setdefault(h, {})[b] = None
        self.cur_parent = parent  # hash of the previous block in the chain (None for the first)
        self.policy.on_register(b)

    def _touch(self, b):
        if self.ref[b] == 0:
            self.policy.remove(b)
            self.stats["hits_from_free"] += 1
        else:
            self.stats["hits_in_use"] += 1
        self.ref[b] += 1
        self.policy.on_hit(b)

    # --- replay ------------------------------------------------------------------
    def run(self, lives, actions, times=None):
        self.times = times
        blocks = [None] * len(lives)    # per life: its blocks in token order
        unhashed = [None] * len(lives)  # per life: extra blocks still without a hash
        pending = [None] * len(lives)   # per life (v2 logs): prompt pos -> block awaiting its hash
        outs = [None] * len(lives)      # per life: output block pos -> hash (parents of later ones)
        k_sim = [0] * len(lives)
        st = self.stats
        for seq, kind, li, arg in actions:
            self.now = seq
            self.t = times[seq] if times is not None else float(seq)
            life = lives[li]
            if kind == "admit":
                k = 0
                kmax = min(life.max_hit_blocks, len(life.chain))
                while k < kmax and life.chain[k] in self.table:
                    k += 1
                mine = []
                for pos in range(k):
                    b = next(iter(self.table[life.chain[pos]]))
                    self._touch(b)
                    mine.append(b)
                # prompt blocks that hit in the real run but miss here are
                # computed at admission
                for pos in range(k, life.log_hit_blocks):
                    b = self._alloc()
                    self._register(b, life.chain[pos], pos, life.chain[pos - 1] if pos else None)
                    mine.append(b)
                    st["extra_prompt_blocks"] += 1
                blocks[li], unhashed[li], pending[li], k_sim[li] = mine, [], {}, k
                outs[li] = {}
                self.cur_life = li
                self.policy.on_admit(life.chain, k, kmax)
                if not life.preempted:
                    st["queries"] += life.n_tokens
                    st["hits"] += k * self.bs
                    st["log_hits"] += life.log_hit_tokens
                st["lives"] += 1
                if k != life.log_hit_blocks:
                    st["lives_hit_differs"] += 1
            elif kind == "prompt":
                if arg < k_sim[li]:
                    continue  # hit here, so no allocation
                b = self._alloc()
                blocks[li].append(b)
                if life.v2:
                    pending[li][arg] = b  # gets its hash at the "preg" action
                    continue
                cs = life.reg_seq.get(arg)
                if times is not None and cs is not None:
                    self.t = times[cs]  # vLLM registers it at its C line
                self._register(b, life.chain[arg], arg, life.chain[arg - 1] if arg else None)
            elif kind == "preg":
                b = pending[li].pop(arg, None)
                if b is not None:  # None: it was a hit here
                    self._register(b, life.chain[arg], arg, life.chain[arg - 1] if arg else None)
            elif kind == "extra":
                b = self._alloc()
                blocks[li].append(b)
                unhashed[li].append(b)
            elif kind == "output":
                if unhashed[li]:
                    h, pos = arg
                    parent = (life.chain[pos - 1] if 0 < pos <= len(life.chain)
                              else outs[li].get(pos - 1))
                    self._register(unhashed[li].pop(0), h, pos, parent)
                    outs[li][pos] = h
                else:
                    st["output_without_block"] += 1
            elif kind == "arrive":
                self.policy.on_arrive(li)
            elif kind == "free":
                first, last = [], []
                for b in reversed(blocks[li]):
                    self.ref[b] -= 1
                    if self.ref[b] == 0:
                        (last if self.hash[b] is not None else first).append(b)
                self.policy.prepend_n(first)
                self.policy.append_n(last)
                blocks[li] = unhashed[li] = pending[li] = None
        return self.summary()

    def summary(self):
        st = self.stats
        q = st["queries"]
        return {
            "policy": self.policy.name,
            "blocks": self.n + 1,
            "token_hit_rate": round(st["hits"] / q, 4) if q else None,
            "log_token_hit_rate": round(st["log_hits"] / q, 4) if q else None,
            "hit_tokens": st["hits"],
            "log_hit_tokens": st["log_hits"],
            "saved_prefill_tokens_vs_log": st["hits"] - st["log_hits"],
            "evictions": st["evictions"],
            "hits_from_free": st["hits_from_free"],
            "hits_in_use": st["hits_in_use"],
            "lives": st["lives"],
            "lives_hit_differs": st["lives_hit_differs"],
            "overflow_blocks": st["overflow_blocks"],
            "output_without_block": st["output_without_block"],
            "policy_stats": dict(getattr(self.policy, "stats", {})),
        }


def run_blocks(run_dir, default=1600):
    """num_gpu_blocks the real run used, read from its experiment.json."""
    try:
        with open(os.path.join(run_dir, "experiment.json")) as fh:
            return int(json.load(fh)["config"]["num_gpu_blocks"])
    except (OSError, KeyError, ValueError):
        return default


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+", help="kv_events.tsv files or run directories")
    p.add_argument("--blocks", type=int, default=None,
                   help="num_gpu_blocks to simulate (default: the run's own, from experiment.json)")
    p.add_argument("--policy", default="lru",
                   help="comma-separated, from: " + ", ".join(sorted(policies.POLICIES))
                   + "; also slruNN (protected NN%%) and dfNN (half-life NN s)")
    p.add_argument("--json", help="write all summaries to this file")
    a = p.parse_args()
    names = a.policy.split(",")
    for n in names:
        if policies.needs_align(n):
            continue
        try:
            policies.make(n, lives=[], actions=[])
        except KeyError:
            p.error(f"unknown policy {n}")
    out = []
    for path in a.logs:
        if os.path.isdir(path):
            path = os.path.join(path, "kv_events.tsv")
        for f in sorted(glob.glob(path)):
            lives, actions, problems, times = logtrace.load(f, with_times=True)
            run = os.path.basename(os.path.dirname(os.path.abspath(f)))
            blocks = a.blocks or run_blocks(os.path.dirname(os.path.abspath(f)))
            print(f"\n=== {run}  blocks={blocks}  trace problems {dict(problems)}")
            print(f"  {'policy':10s}{'hit rate':>9s}{'vs real':>9s}{'hit tokens':>12s}{'evictions':>11s}"
                  f"{'free hits':>11s}{'diff lives':>11s}{'overflow':>9s}")
            ctx = None
            if any(policies.needs_align(n, actions) for n in names):
                ctx = alignmod.align(os.path.dirname(os.path.abspath(f)), lives, actions, times)
            for n in names:
                pol = policies.make(n, lives=lives, actions=actions, ctx=ctx)
                s = Simulator(blocks, pol).run(lives, actions, times)
                s["log"] = run
                s["trace_problems"] = dict(problems)
                out.append(s)
                print(f"  {n:10s}{s['token_hit_rate']:>9.4f}{s['log_token_hit_rate']:>9.4f}"
                      f"{s['hit_tokens']:>12d}{s['evictions']:>11d}{s['hits_from_free']:>11d}"
                      f"{s['lives_hit_differs']:>11d}{s['overflow_blocks']:>9d}")
                if s["policy_stats"]:
                    print(f"  {'':10s}{s['policy_stats']}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
