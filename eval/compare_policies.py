"""Compare eviction policies run side by side (Phase 6.6, and the Phase 7 matrix).

Run labels are <scenario>_<policy> (e.g. oneoff30_r10_df30qi). For every scenario, one row per
policy: hit rate, goodput, SLO attainment, latency, and the change in goodput against LRU.

    python eval/compare_policies.py results/raw/phase6_compare [--sim] [--parity] [--json out.json]

--sim     replay the scenario's LRU event log in the simulator with every policy: the
          predicted hit rate at the same point (and Belady's upper bound)
--parity  replay every run's event log with the run's own policy: must be IDENTICAL
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))

ORDER = ["off", "lru", "slru75", "s3fifo", "df30q", "df30qi"]
NAMES = {"off": "caching off", "lru": "LRU", "slru75": "SLRU 75%", "s3fifo": "S3-FIFO",
         "df30q": "ours (6.2)", "df30qi": "ours"}
SIM_POLICIES = ["lru", "slru75", "s3fifo", "df30qi", "belady"]


def load_runs(paths):
    runs = []
    for p in paths:
        dirs = [p] if os.path.exists(os.path.join(p, "summary.json")) else \
            sorted(os.path.dirname(x) for x in glob.glob(os.path.join(p, "*", "summary.json")))
        for d in dirs:
            with open(os.path.join(d, "experiment.json")) as f:
                label = json.load(f)["label"]
            with open(os.path.join(d, "summary.json")) as f:
                s = json.load(f)
            scen, _, pol = label.rpartition("_")
            runs.append({"dir": d, "label": label, "scenario": scen, "policy": pol, "s": s})
    # keep the latest run per label
    latest = {}
    for r in sorted(runs, key=lambda r: r["dir"]):
        latest[r["label"]] = r
    return list(latest.values())


def _predict(run_dir):
    import logtrace
    import policies
    from simulate import Simulator, run_blocks
    lives, actions, _, times = logtrace.load(os.path.join(run_dir, "kv_events.tsv"), with_times=True)
    out = {}
    for name in SIM_POLICIES:
        p = policies.make(name, lives=lives, actions=actions)
        out[name] = Simulator(run_blocks(run_dir), p).run(lives, actions, times)["token_hit_rate"]
    return run_dir, out


def _parity(run_dir):
    import io
    from contextlib import redirect_stdout

    import parity
    buf = io.StringIO()
    with redirect_stdout(buf):
        ok = parity.check(run_dir)
    return run_dir, ok, buf.getvalue().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--json")
    a = ap.parse_args()
    runs = load_runs(a.paths)
    scens = sorted({r["scenario"] for r in runs}, key=lambda s: [r["dir"] for r in runs if r["scenario"] == s][0])
    logs = [r["dir"] for r in runs if os.path.exists(os.path.join(r["dir"], "kv_events.tsv"))]
    pred, par = {}, {}
    with Pool(a.procs) as pool:
        if a.sim:
            lru_logs = [r["dir"] for r in runs if r["policy"] == "lru" and r["dir"] in logs]
            pred = dict(pool.map(_predict, lru_logs))
        if a.parity:
            par = {d: (ok, line) for d, ok, line in pool.map(_parity, logs)}

    out = []
    for scen in scens:
        rows = sorted([r for r in runs if r["scenario"] == scen],
                      key=lambda r: ORDER.index(r["policy"]) if r["policy"] in ORDER else 99)
        base = next((r for r in rows if r["policy"] == "lru"), None)
        p = pred.get(base["dir"]) if base else None
        print(f"\n=== {scen}")
        print(f"  {'policy':12s}{'hit':>7s}{'sim':>7s}{'goodput':>9s}{'vs LRU':>8s}{'SLO':>8s}"
              f"{'TTFT p50':>10s}{'TTFT p99':>10s}{'TPOT p50':>10s}{'TPOT p99':>10s}{'replay':>11s}")
        for r in rows:
            s = r["s"]
            g = s["goodput_req_s"]
            vs = f"{100 * (g / base['s']['goodput_req_s'] - 1):+.1f}%" if base and r is not base else ""
            sim = f"{p[r['policy']]:.3f}" if p and r["policy"] in p else ""
            rep = ""
            if r["dir"] in par:
                rep = "IDENTICAL" if par[r["dir"]][0] else "DIFFERENT"
            print(f"  {NAMES.get(r['policy'], r['policy']):12s}{s['token_hit_rate_server']:>7.3f}{sim:>7s}"
                  f"{g:>9.3f}{vs:>8s}{s['slo_attainment']:>8.3f}{s['ttft_ms']['p50']:>10.1f}"
                  f"{s['ttft_ms']['p99']:>10.1f}{s['tpot_ms']['p50']:>10.2f}{s['tpot_ms']['p99']:>10.2f}{rep:>11s}")
            out.append({"scenario": scen, "policy": r["policy"], "dir": r["dir"],
                        "hit": s["token_hit_rate_server"], "sim_hit": p.get(r["policy"]) if p else None,
                        "goodput": g, "slo": s["slo_attainment"], "ttft": s["ttft_ms"], "tpot": s["tpot_ms"],
                        "replay_identical": par[r["dir"]][0] if r["dir"] in par else None})
        if p:
            print(f"  (simulator on the LRU log: Belady upper bound {p['belady']:.3f})")
    if par:
        bad = [line for ok, line in par.values() if not ok]
        print(f"\nreplay with each run's own policy: {len(par) - len(bad)}/{len(par)} IDENTICAL")
        for line in bad:
            print("  " + line)
    print("\nhit = token hit rate (server); sim = simulator's prediction from the LRU log at the same "
          "point; goodput = requests/s meeting the SLO (TTFT <= 300 ms, TPOT <= 35 ms)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
