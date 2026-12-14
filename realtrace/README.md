# realtrace/: our eviction policy on real production traffic

## Question
Every result so far (Phases 3-7) uses synthetic traffic from `workload/make_trace.py`: Zipf
document popularity, Poisson arrivals, drift and one-off bursts that we designed. The policy
(decayed frequency, 30 s half-life) was also chosen on such traces. Does it still beat vLLM's
LRU on real traffic, and on which kind of traffic does it not?

## Data
The public Mooncake FAST'25 traces (Kimi's serving system), one hour of online requests each:

| Trace | Requests | Avg input | Avg output | Arrivals |
|---|---:|---:|---:|---|
| conversation | 12,031 | 12,035 | 343 | real timestamps |
| toolagent | 23,608 | 8,596 | 182 | real timestamps |
| synthetic | 3,993 | 15,325 | 149 | Poisson (built from public datasets) |

Each request gives its arrival time, input and output length, and the hash of every 512-token
prefix block (same hash = reusable prefix). No text is included, so these traces can only be
replayed in the simulator (`sim/`), not on the GPU.

    bash realtrace/download.sh        # into realtrace/data/ (not committed)

## Status
- [ ] trace statistics
- [ ] conversion to the simulator's input
- [ ] policy comparison over cache sizes
- [ ] interpretation
