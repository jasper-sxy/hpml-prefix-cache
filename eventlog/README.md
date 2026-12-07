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
| `ev` | `Q` admission lookup, `A` block allocated, `E` cached block evicted, `C` full block registered, `H` prefix-cache hit, `F` block returned to the free queue, `R` prefix cache reset; from Phase 6 (log v2) also `W` request arrived (waiting), `D` admission decided (before its hits), `X` request released its blocks |
| `req` | request id the scheduler was working on |
| `blk` | block id |
| `pos` | position in the prompt's block chain (0 = first block), -1 if none |
| `hash` | first 8 bytes of the block hash, hex |
| `extra` | `W`: `prompt_tokens`; `D`: `tokens,hit_tokens`; `Q`: `prompt_tokens,hit_tokens,preempted`; `H`: `free` (from the free queue) or `shared` (in use by another request); `F`: `tail` (cached, kept longest) or `head` (no hash, reused first) |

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

## Log v2 (Phase 6)

Three line types were added so that the simulator can replay a run exactly as our
eviction policies saw it (`sim/parity.py`):

- `W` when a request arrives and starts waiting: queue protection starts here;
- `D` when an admission is decided, before its hits are touched: decayed-frequency counts
  are updated at this time, and the replay admits the request here;
- `X` when a request releases its blocks (finished or preempted). Its `F` lines follow, but
  only for blocks that became free; a request whose blocks were all still shared by others
  wrote no `F` line at all in v1 logs, so the replay kept those blocks in use. In the real
  Phase 6.2 runs this never happened (0 such releases), so it did not affect the Phase 5 numbers.

The log is also flushed to disk every 0.5 s by a background thread: in v1 the last
fraction of a second could be lost when vLLM force-kills the engine process at shutdown.

