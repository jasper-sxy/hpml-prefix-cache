"""Match the admissions in an event log to the requests the client sent.

The event log knows when vLLM admitted a request, not when it arrived. The
client's requests.jsonl knows when each request was sent (start_s) and which
document and popularity phase it belongs to. vLLM admits waiting requests in
arrival order (FCFS), so the k-th first admission in the log is the k-th
request sent; we check every pair by prompt length and allow small local
reorderings (requests sent within the same few milliseconds).

Clocks: the log counts seconds from the engine start, the client from its
replay start. offset = min over requests of (admit time - send time), i.e. the
fastest admission is taken as "no waiting"; arrival on the log clock is then
send time + offset.

    python sim/align.py results/raw/phase4_eventlog_b1600/*_log_*

prints, per run, how many admissions were matched and how long requests
waited between arrival and admission (the waiting queue that a queue-aware
policy could look at).
"""
import argparse
import bisect
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logtrace  # noqa: E402

WINDOW = 8  # how far ahead in send order a match may be found
STALE = 50  # a request passed over this many times is assumed never admitted
NOT_A_REGIME = {"burst", "oneoff"}  # labels of requests mixed into the regular stream


def load_requests(run_dir):
    rows = []
    with open(os.path.join(run_dir, "requests.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("prompt_tokens"):
                rows.append(r)
    rows.sort(key=lambda r: r["start_s"])
    return rows


def align(run_dir, lives, actions, times):
    """Return a dict with, per life index: arrival time (log clock), request row,
    plus run-level statistics. Preempted re-admissions inherit their request."""
    rows = load_requests(run_dir)
    firsts = [(seq, li) for seq, kind, li, _ in actions
              if kind == "admit" and not lives[li].preempted]
    # Look at the first WINDOW not-yet-matched requests in send order. A request
    # that never shows up in the log (e.g. it failed) would otherwise block the
    # window, so a request skipped STALE times is given up.
    pending = list(range(len(rows)))  # unmatched request indices, in send order
    skipped = [0] * len(rows)
    match, unmatched, given_up = {}, 0, 0
    for seq, li in firsts:
        for k, j in enumerate(pending[:WINDOW]):
            if rows[j]["prompt_tokens"] == lives[li].n_tokens:
                match[li] = (seq, j)
                del pending[k]
                for jj in pending[:k]:
                    skipped[jj] += 1
                break
        else:
            unmatched += 1
        while pending and skipped[pending[0]] > STALE:
            pending.pop(0)
            given_up += 1
    offset = min(times[seq] - rows[j]["start_s"] for seq, j in match.values()) if match else 0.0
    by_req = {lives[li].req: j for li, (_, j) in match.items()}
    arrival, row_of = {}, {}
    for li, life in enumerate(lives):
        j = by_req.get(life.req)
        if j is not None:
            arrival[li] = rows[j]["start_s"] + offset
            row_of[li] = rows[j]
    waits = np.array([times[seq] - arrival[li] for li, (seq, _) in match.items()])

    # popularity regime over time: the phase label of regular requests (burst and
    # one-off requests are mixed into the regular stream, so they do not start one)
    regimes = []  # (start time on log clock, label)
    for r in rows:
        if r.get("phase") in NOT_A_REGIME:
            continue
        t = r["start_s"] + offset
        if not regimes or regimes[-1][1] != r["phase"]:
            regimes.append((t, r["phase"]))
    starts = [t for t, _ in regimes]

    def regime_at(t):
        i = bisect.bisect_right(starts, t) - 1
        return regimes[max(i, 0)][1] if regimes else "all"

    return {
        "arrival": arrival, "row": row_of, "regime_at": regime_at, "regimes": regimes,
        "stats": {
            "first_admissions": len(firsts), "matched": len(match), "unmatched": unmatched,
            "requests_never_admitted": given_up + len(pending),
            "requests_sent": len(rows), "offset_s": round(offset, 4),
            "wait_ms": {q: round(1000 * float(np.percentile(waits, q)), 1) for q in (50, 90, 99)}
            if len(waits) else {},
            "wait_ms_max": round(1000 * float(waits.max()), 1) if len(waits) else None,
            "regimes": [lab for _, lab in regimes],
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    a = p.parse_args()
    for g in a.run_dirs:
        for d in sorted(glob.glob(g)):
            if not os.path.exists(os.path.join(d, "kv_events.tsv")):
                continue
            lives, actions, _, times = logtrace.load(os.path.join(d, "kv_events.tsv"), with_times=True)
            s = align(d, lives, actions, times)["stats"]
            print(f"=== {os.path.basename(os.path.normpath(d))}")
            print(f"  matched {s['matched']}/{s['first_admissions']} admissions "
                  f"({s['unmatched']} unmatched; {s['requests_sent']} requests sent, "
                  f"{s['requests_never_admitted']} of them not in the log), "
                  f"clock offset {s['offset_s']} s")
            print(f"  wait from arrival to admission: p50 {s['wait_ms'].get(50)} ms, "
                  f"p90 {s['wait_ms'].get(90)} ms, p99 {s['wait_ms'].get(99)} ms, max {s['wait_ms_max']} ms")
            print(f"  popularity regimes: {s['regimes']}")


if __name__ == "__main__":
    main()
