"""HPML Phase 4.2: add the block event log (KV_EVENT_LOG) to our vLLM fork.

Usage (from the hpml repo root):
    python patches/patch_vllm_evlog.py third_party/vllm

Inserts logging hooks into block_pool.py and kv_cache_manager.py. The logger
itself (vllm/v1/core/kv_event_log.py) and its test
(tests/v1/core/test_kv_event_log.py) are separate new files in the fork.
Every hook is guarded by "if ... evlog is not None", so with KV_EVENT_LOG
unset vLLM behaves exactly as before. Safe to re-run: it stops if the
patch is already applied.
"""
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "third_party/vllm")

BP = "vllm/v1/core/block_pool.py"
KM = "vllm/v1/core/kv_cache_manager.py"

EDITS = [
    # ---------------- block_pool.py ----------------
    (BP, "import",
     "from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector\n",
     "from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector\n"
     "from vllm.v1.core.kv_event_log import get_event_log, short_hash\n"),

    (BP, "init",
     "        self.kv_event_queue: list[KVCacheEvent] = []\n",
     "        self.kv_event_queue: list[KVCacheEvent] = []\n"
     "\n"
     "        # HPML: optional block event log (env KV_EVENT_LOG); None when off.\n"
     "        self.evlog = get_event_log() if medium == MEDIUM_GPU else None\n"
     "        if self.evlog is not None:\n"
     "            logger.info(\"KV event log enabled: %s\", self.evlog.path)\n"),

    (BP, "pos helper",
     "    def get_cached_block(\n",
     "    def _evlog_pos(self, block: KVCacheBlock) -> int:\n"
     "        \"\"\"Chain position of a cached block (0 = first block), or -1.\"\"\"\n"
     "        n = block.block_hash_num_tokens\n"
     "        return -1 if n is None else n // self.hash_block_size - 1\n"
     "\n"
     "    def get_cached_block(\n"),

    (BP, "cache_full_blocks -> C",
     "            self._insert_block_hash(\n"
     "                block_hash_with_group_id,\n"
     "                blk,\n"
     "                num_tokens=num_hash_tokens,\n"
     "            )\n",
     "            self._insert_block_hash(\n"
     "                block_hash_with_group_id,\n"
     "                blk,\n"
     "                num_tokens=num_hash_tokens,\n"
     "            )\n"
     "            if self.evlog is not None:\n"
     "                self.evlog.req = request.request_id\n"
     "                self.evlog.emit(\n"
     "                    \"C\",\n"
     "                    blk.block_id,\n"
     "                    num_hash_tokens // block_size - 1,\n"
     "                    short_hash(block_hash_with_group_id),\n"
     "                )\n"),

    (BP, "get_new_blocks -> A",
     "                    self.metrics_collector.on_block_allocated(block)\n"
     "        return ret\n",
     "                    self.metrics_collector.on_block_allocated(block)\n"
     "        if self.evlog is not None:\n"
     "            for block in ret:\n"
     "                self.evlog.emit(\"A\", block.block_id, -1, \"-\")\n"
     "        return ret\n"),

    (BP, "evict -> E",
     "        evicted_hashes = self._remove_cached_block_hashes(block)\n",
     "        if self.evlog is not None and block.block_hash is not None:\n"
     "            self.evlog.emit(\n"
     "                \"E\",\n"
     "                block.block_id,\n"
     "                self._evlog_pos(block),\n"
     "                short_hash(block.block_hash),\n"
     "            )\n"
     "        evicted_hashes = self._remove_cached_block_hashes(block)\n"),

    (BP, "touch -> H",
     "            # ref_cnt=0 means this block is in the free list (i.e. eviction\n",
     "            if self.evlog is not None:\n"
     "                self.evlog.emit(\n"
     "                    \"H\",\n"
     "                    block.block_id,\n"
     "                    self._evlog_pos(block),\n"
     "                    short_hash(block.block_hash),\n"
     "                    \"free\" if block.ref_cnt == 0 else \"shared\",\n"
     "                )\n"
     "            # ref_cnt=0 means this block is in the free list (i.e. eviction\n"),

    (BP, "free_blocks -> F",
     "        self.free_block_queue.append_n(blocks_to_evict_last)\n",
     "        self.free_block_queue.append_n(blocks_to_evict_last)\n"
     "        if self.evlog is not None:\n"
     "            for block in blocks_to_evict_first:\n"
     "                self.evlog.emit(\"F\", block.block_id, -1, \"-\", \"head\")\n"
     "            for block in blocks_to_evict_last:\n"
     "                self.evlog.emit(\n"
     "                    \"F\",\n"
     "                    block.block_id,\n"
     "                    self._evlog_pos(block),\n"
     "                    short_hash(block.block_hash),\n"
     "                    \"tail\",\n"
     "                )\n"),

    (BP, "reset -> R",
     "        logger.info(\"Successfully reset prefix cache\")\n",
     "        logger.info(\"Successfully reset prefix cache\")\n"
     "        if self.evlog is not None:\n"
     "            self.evlog.emit(\"R\", -1, -1, \"-\")\n"),

    # ---------------- kv_cache_manager.py ----------------
    (KM, "stats -> Q",
     "    def record_prefix_cache_stats(self, request: Request, num_hits: int) -> None:\n",
     "    def record_prefix_cache_stats(self, request: Request, num_hits: int) -> None:\n"
     "        evlog = self.block_pool.evlog\n"
     "        if evlog is not None and self.prefix_cache_lookup_enabled(request):\n"
     "            evlog.req = request.request_id\n"
     "            preempted = int(request.num_preemptions > 0)\n"
     "            evlog.emit(\n"
     "                \"Q\", -1, -1, \"-\", f\"{request.num_tokens},{num_hits},{preempted}\"\n"
     "            )\n"),

    (KM, "allocate_slots sets req",
     "        \"\"\"\n"
     "        # A step may need no slots of its own while still adopting computed\n",
     "        \"\"\"\n"
     "        if self.block_pool.evlog is not None:\n"
     "            self.block_pool.evlog.req = request.request_id\n"
     "        # A step may need no slots of its own while still adopting computed\n"),

    (KM, "free sets req",
     "        self.coordinator.free(request.request_id)\n",
     "        if self.block_pool.evlog is not None:\n"
     "            self.block_pool.evlog.req = request.request_id\n"
     "        self.coordinator.free(request.request_id)\n"),
]


def main() -> None:
    if not (ROOT / "vllm/v1/core/kv_event_log.py").exists():
        sys.exit("Create vllm/v1/core/kv_event_log.py first.")
    bp = (ROOT / BP).read_text()
    if "get_event_log" in bp:
        sys.exit("Already patched (block_pool.py imports get_event_log). Nothing to do.")

    texts: dict[str, str] = {}
    for rel, name, old, new in EDITS:
        text = texts.setdefault(rel, (ROOT / rel).read_text())
        n = text.count(old)
        if n != 1:
            sys.exit(f"[{name}] anchor found {n} times in {rel} (expected 1); "
                     "the fork has changed, nothing was written.")
        texts[rel] = text.replace(old, new)
        print(f"ok  {rel:36s} {name}")

    for rel, text in texts.items():
        (ROOT / rel).write_text(text)
    print("patched", ", ".join(texts))


if __name__ == "__main__":
    main()
