# eventlog/

Tools for the block event log that our vLLM fork writes when `KV_EVENT_LOG` is set
(Phase 4; the logger is `third_party/vllm/vllm/v1/core/kv_event_log.py`, and how eviction
works is explained in `docs/vllm_eviction_notes.md`).

To turn the log on for a run, set `event_log: true` in its config entry; the server then
writes `kv_events.tsv` into the run directory. Logs stay in `results/raw/` (not in git).

## Log format

Tab-separated, one line per event, after a `#` comment line with the process id and wall-clock
start time:

| Column | Meaning |
|---|---|
| `t` | seconds since the log was opened |
| `ev` | `Q` admission lookup, `A` block allocated, `E` cached block evicted, `C` full block registered, `H` prefix-cache hit, `F` block returned to the free queue, `R` prefix cache reset |
| `req` | request id the scheduler was working on |
| `blk` | block id |
| `pos` | position in the prompt's block chain (0 = first block), -1 if none |
| `hash` | first 8 bytes of the block hash, hex |
| `extra` | `Q`: `prompt_tokens,hit_tokens,preempted`; `H`: `free` (from the free queue) or `shared` (in use by another request); `F`: `tail` (cached, kept longest) or `head` (no hash, reused first) |

## Scripts

    python eventlog/analyze_events.py results/raw/phase4_eventlog_b1600/*_log_*
    python eventlog/compare_overhead.py results/raw/phase4_eventlog_b1600

`analyze_events.py` checks each log against vLLM's own counters (totals against `/metrics`,
hits per request, every eviction against its registration), then summarizes the evictions:
how many evicted blocks had never been hit, how many were recomputed later, and how long a
freed block survives in the queue. It writes `eventlog_summary.json` into each run directory
and exits 1 if a check fails.

`compare_overhead.py` pairs `<label>_log` with `<label>_nolog` runs and prints goodput and
latency with the log on and off.
