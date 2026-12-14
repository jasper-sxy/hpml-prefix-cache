"""Phase 8: demo dashboard. Recorded GPU runs -> one self-contained HTML page.

The page replays runs of the same trace under different configurations (caching off, LRU,
ours, ...) side by side: goodput, SLO attainment, token hit rate and TTFT p99 up to the
playhead, the same over time, and which documents were served from the cache. It only shows
what the runs recorded; nothing is simulated, so it needs no GPU and no server.

Inputs (any mix; a folder is searched for both):
  run directories    results/raw/<exp>/<run>/ with requests.jsonl, experiment.json,
                     trace_meta.json and, for the KV-usage panel, timeseries.jsonl
  *.json.gz bundles  the per-request records under results/supplement/*/measurements/

Runs are grouped by trace: same model, KV budget, scenario and rate form one scenario, and
each seed is one trace of it. The last section of the page comes from the committed tables
(results/tables/phase7/phase7.json and results/tables/xmodel/*/phase7.json).

Usage:
  python demo/build_demo.py results/supplement/burst_drift/measurements
  python demo/build_demo.py results/raw/phase8_guardrails results/raw/demo -o demo/demo.html
"""
import argparse
import bisect
import glob
import gzip
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "client"))
from metrics import tpot_ms  # noqa: E402  (the SLO test must be the one the tables use)

WIN_S = 10  # rolling window of the time charts and column width of the document map, seconds
BANDS = [(0, 10, "Top 10"), (10, 20, "11-20"), (20, 40, "21-40"), (40, None, "41-{n}")]
POLICY_ORDER = ["off", "lru", "slru", "s3fifo", "ours_lfu", "ours_noqueue", "ours"]
POLICY_LABEL = {"off": "Caching off", "lru": "LRU", "slru": "Segmented LRU", "s3fifo": "S3-FIFO",
                "ours_lfu": "Ours without decay", "ours_noqueue": "Ours without queue protection",
                "ours": "Ours"}
MODEL_LABEL = {"Qwen/Qwen2.5-3B-Instruct": "Qwen2.5-3B", "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
               "meta-llama/Llama-3.2-3B-Instruct": "Llama-3.2-3B",
               "microsoft/Phi-4-mini-instruct": "Phi-4-mini"}


# --- loading -----------------------------------------------------------------------------
def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def load_run_dir(d):
    exp = load_json(os.path.join(d, "experiment.json"), {})
    return {"name": os.path.basename(os.path.normpath(d)), "experiment": exp,
            "trace_meta": load_json(os.path.join(d, "trace_meta.json"), {}),
            "run": load_json(os.path.join(d, "run.json"), {}),
            "requests": load_jsonl(os.path.join(d, "requests.jsonl")),
            "series": load_jsonl(os.path.join(d, "timeseries.jsonl"))}


def load_bundle(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        b = json.load(f)
    return {"name": b.get("name") or os.path.basename(path).replace(".json.gz", ""),
            "experiment": b.get("experiment", {}), "trace_meta": b.get("trace_meta", {}),
            "run": b.get("run", {}),
            "requests": [dict(zip(b["fields"], row)) for row in b["requests"]],
            "series": b.get("timeseries") or []}


def find_runs(paths):
    found = []
    for p in paths:
        if os.path.isfile(p):
            found.append(p)
        elif os.path.exists(os.path.join(p, "requests.jsonl")):
            found.append(p)
        else:
            found += sorted(glob.glob(os.path.join(p, "**", "*.json.gz"), recursive=True))
            found += sorted(os.path.dirname(x) for x in
                            glob.glob(os.path.join(p, "**", "requests.jsonl"), recursive=True))
    runs = []
    for p in found:
        r = load_run_dir(p) if os.path.isdir(p) else load_bundle(p)
        if r["requests"] and (r["experiment"].get("status") in (None, "done")):
            runs.append(r)
    return runs


# --- what a run is -------------------------------------------------------------------------
def policy_key(config):
    if not config.get("prefix_caching", True):
        return "off"
    pol = (config.get("policy") or "lru").lower()
    env = config.get("env") or {}
    if pol == "df":
        if str(env.get("KV_EVICT_HALF_LIFE", 30)).lower() == "inf":
            return "ours_lfu"
        if str(env.get("KV_EVICT_QUEUE_PROTECT", 1)) in ("0", "False", "false"):
            return "ours_noqueue"
        return "ours"
    return {"lru_iface": "lru"}.get(pol, pol)


def trace_args(run):
    """Trace generator arguments: from trace_meta.json, else parsed from the trace file name."""
    args = dict((run["trace_meta"] or {}).get("args") or {})
    name = os.path.basename((run["experiment"].get("config") or {}).get("trace")
                            or run["run"].get("trace") or "")
    pats = {"prefix_len": r"L(\d+)", "alpha": r"_a([\d.]+)", "rate": r"_r([\d.]+)",
            "duration": r"_T([\d.]+)", "drift_at": r"_drift([\d.]+)", "burst_at": r"_burst([\d.]+)",
            "oneoff_frac": r"_oneoff([\d.]+)", "seed": r"_s(\d+)\.jsonl", "drift_every": r"_driftevery([\d.]+)"}
    for key, pat in pats.items():
        if args.get(key) is None:
            m = re.search(pat, name)
            if m:
                args[key] = float(m.group(1)) if key != "seed" else int(m.group(1))
    return args


def scenario(run):
    a, cfg = trace_args(run), run["experiment"].get("config") or {}
    dur = float(a.get("duration") or max(r["scheduled_s"] for r in run["requests"]))
    parts, event = [], None
    if a.get("drift_every"):
        parts.append(f"popularity re-ranked every {a['drift_every']:g} s")
    elif a.get("drift_at") is not None:
        event = {"t": a["drift_at"] * dur, "label": "popularity re-ranked"}
        parts.append(f"popularity drift at {event['t']:g} s")
    if a.get("burst_at") is not None:
        n = int(a.get("burst_size") or 20)
        event = {"t": a["burst_at"] * dur, "label": f"burst of {n} one-off documents"}
        parts.append(f"burst of {n} one-off documents at {event['t']:g} s")
    if a.get("oneoff_frac"):
        parts.append(f"{100 * a['oneoff_frac']:g}% one-off requests")
    kind = ", ".join(parts) or "stable popularity"
    kind = kind[0].upper() + kind[1:]
    model = cfg.get("model") or a.get("model") or run["run"].get("model") or "?"
    blocks = cfg.get("num_gpu_blocks")
    rate = a.get("rate")
    label = kind + (f", {rate:g} req/s" if rate else "")
    detail = [MODEL_LABEL.get(model, model.split("/")[-1])]
    if blocks:
        detail.append(f"{blocks:,} KV blocks")
    if a.get("n_docs"):
        detail.append(f"{int(a['n_docs'])} documents, Zipf {a.get('alpha', '?')}")
    if a.get("prefix_len"):
        detail.append(f"{int(a['prefix_len']):,}-token prefixes")
    key = (model, blocks, kind, rate, a.get("alpha"), a.get("prefix_len"))
    return {"key": key, "label": label, "detail": " · ".join(detail), "event": event,
            "duration": dur, "seed": a.get("seed", 0), "rate": rate, "blocks": blocks,
            "n_docs": int(a["n_docs"]) if a.get("n_docs") else None,
            "slo": {"ttft": float(cfg.get("slo_ttft_ms", 300)), "tpot": float(cfg.get("slo_tpot_ms", 35))}}


# --- per-run numbers -----------------------------------------------------------------------
def doc_rows(reqs, n_docs=None):
    """Row of every document in the document map: regular documents by request count (most
    requested first, counted before a drift), all one-off documents folded into the last row."""
    counts, regular = {}, set()
    for r in reqs:
        if r["phase"] in ("burst", "oneoff"):
            continue
        regular.add(r["doc_id"])
        if r["phase"] != "after":
            counts[r["doc_id"]] = counts.get(r["doc_id"], 0) + 1
    order = sorted(regular, key=lambda d: (-counts.get(d, 0), d))
    if n_docs and len(order) > n_docs:
        order = order[:n_docs]
    return {d: i for i, d in enumerate(order)}, len(order)


def rnd(x, nd=2):
    return None if x is None else round(float(x) + 1e-9, nd)  # .x5 rounds up, as in the tables


def per_run(run, sc, rows, n_rows):
    reqs = run["requests"]
    S = int(math.ceil(sc["duration"]))
    nb = int(math.ceil(S / WIN_S))
    slo = sc["slo"]
    arr, met, cached, prompt = ([0] * S for _ in range(4))
    inflight = [0.0] * S
    heat_p, heat_c = [0] * ((n_rows + 1) * nb), [0] * ((n_rows + 1) * nb)
    lat = []
    for r in reqs:
        s = min(S - 1, max(0, int(r["scheduled_s"])))
        arr[s] += 1
        ok = bool(r["ok"])
        if ok:
            tp = tpot_ms(r)
            if r["ttft_ms"] <= slo["ttft"] and (tp is None or tp <= slo["tpot"]):
                met[s] += 1
            lat.append((r["scheduled_s"], r["ttft_ms"]))
            pt, ct = r.get("prompt_tokens") or 0, r.get("cached_tokens") or 0
            cached[s] += ct
            prompt[s] += pt
            cell = rows.get(r["doc_id"], n_rows) * nb + min(nb - 1, s // WIN_S)
            heat_p[cell] += pt
            heat_c[cell] += ct
        a, b = max(0.0, r["start_s"]), min(float(S), r["end_s"])
        k = int(a)
        while k < b and k < S:  # seconds this request was in flight, spread over the bins
            inflight[k] += min(b, k + 1) - max(a, k)
            k += 1
    lat.sort()
    ts = [x[0] for x in lat]
    ttft = np.array([x[1] for x in lat], dtype=float)
    p99cum, p99roll = [], []
    for s in range(1, S + 1):
        hi = bisect.bisect_left(ts, s) if s < S else len(ts)
        lo = bisect.bisect_left(ts, s - WIN_S)
        p99cum.append(rnd(np.percentile(ttft[:hi], 99), 1) if hi else None)
        p99roll.append(rnd(np.percentile(ttft[lo:hi], 99), 1) if hi > lo else None)
    kv = None
    blocks = sc["blocks"]
    samples = [(row["t_s"], row["kv_cache_usage_perc"]) for row in run["series"]
               if "kv_cache_usage_perc" in row and 0 <= row.get("t_s", -1) < S]
    if samples and blocks:
        acc = [[] for _ in range(S)]
        for t, u in samples:
            acc[int(t)].append(u)
        kv = [rnd(blocks * sum(v) / len(v), 0) if v else None for v in acc]
    exp = run["experiment"]
    start = min(r["start_s"] for r in reqs)
    pol = policy_key(exp.get("config") or {})
    return {"policy": pol, "label": POLICY_LABEL.get(pol, pol), "name": run["name"],
            "gpu": exp.get("gpu"), "commit": exp.get("git_commit"),
            "fork": (exp.get("versions") or {}).get("vllm_fork_commit"),
            "n": len(reqs), "duration_s": rnd(max(r["end_s"] for r in reqs) - start, 2),
            "arr": arr, "met": met, "cached": cached, "prompt": prompt,
            "p99cum": p99cum, "p99roll": p99roll, "inflight": [rnd(x, 2) for x in inflight],
            "kv": kv, "heat_p": heat_p, "heat_c": heat_c}


def final_numbers(run_out):
    """End-of-run numbers as the page shows them at the last second (for tests and checks)."""
    n, p = sum(run_out["arr"]), sum(run_out["prompt"])
    return {"goodput_req_s": sum(run_out["met"]) / run_out["duration_s"],
            "slo_attainment": sum(run_out["met"]) / n,
            "cached_token_share": sum(run_out["cached"]) / p if p else None,
            "ttft_p99": run_out["p99cum"][-1]}


def build_groups(runs):
    groups = {}
    for run in runs:
        sc = scenario(run)
        g = groups.setdefault(sc["key"], {"sc": sc, "seeds": {}})
        g["seeds"].setdefault(sc["seed"], []).append(run)
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        sc = g["sc"]
        # one row count for the whole scenario: a trace may never ask for some document
        maps = {seed: doc_rows(g["seeds"][seed][0]["requests"], sc["n_docs"]) for seed in g["seeds"]}
        n_rows = sc["n_docs"] or max(n for _, n in maps.values())
        seeds = []
        for seed in sorted(g["seeds"]):
            members = g["seeds"][seed]
            rows = maps[seed][0]
            done = {}
            for run in members:  # one run per configuration; the latest wins
                o = per_run(run, sc, rows, n_rows)
                if o["policy"] not in done or o["name"] > done[o["policy"]]["name"]:
                    done[o["policy"]] = o
            order = sorted(done, key=lambda p: POLICY_ORDER.index(p) if p in POLICY_ORDER else 99)
            seeds.append({"seed": seed, "runs": [done[p] for p in order]})
        bands = []
        for lo, hi, name in BANDS:
            hi = n_rows if hi is None else min(hi, n_rows)
            if hi > lo:
                bands.append({"label": name.format(n=n_rows), "lo": lo, "hi": hi})
        nb = int(math.ceil(sc["duration"] / WIN_S))
        if any(any(r["heat_p"][n_rows * nb:]) for s in seeds for r in s["runs"]):
            bands.append({"label": "One-off", "lo": n_rows, "hi": n_rows + 1})
        out.append({"id": "g%d" % len(out), "label": sc["label"], "detail": sc["detail"],
                    "event": sc["event"], "duration": int(math.ceil(sc["duration"])),
                    "slo": sc["slo"], "blocks": sc["blocks"], "n_rows": n_rows, "bands": bands,
                    "seeds": seeds})
    return out


# --- the committed result tables -----------------------------------------------------------
SCEN_LABEL = {"stable": "stable", "oneoff30": "30% one-off", "b800_stable": "stable, 800 blocks",
              "b800_oneoff30": "30% one-off, 800 blocks"}


def peak_rows(path, model):
    data = load_json(path)
    rows = []
    for scen, by_pol in ((data or {}).get("peaks") or {}).items():
        if "lru" not in by_pol or "ours" not in by_pol:
            continue
        ch = by_pol["ours"].get("change_vs_lru_pct") or []
        rows.append({"model": model, "scenario": SCEN_LABEL.get(scen, scen),
                     "lru": rnd(by_pol["lru"]["peak_mean"]), "ours": rnd(by_pol["ours"]["peak_mean"]),
                     "change": rnd(np.mean(ch), 1) if ch else None,
                     "sd": rnd(np.std(ch, ddof=1), 1) if len(ch) > 1 else None,
                     "ahead": f"{sum(c > 0 for c in ch)}/{len(ch)}",
                     "hit_lru": rnd(100 * by_pol["lru"]["hit_mean"], 1),
                     "hit_ours": rnd(100 * by_pol["ours"]["hit_mean"], 1)})
    return rows, data


def off_peak(data, scen="off"):
    """Peak goodput with caching off: per seed the best rate, then the mean over seeds."""
    best = {}
    for r in (data or {}).get("runs", []):
        if r["scen"] == scen and r["pol"] == "off":
            best[r["seed"]] = max(best.get(r["seed"], 0.0), r["goodput"])
    return rnd(np.mean(list(best.values()))) if best else None


def build_summary(tables):
    rows, base = peak_rows(os.path.join(tables, "phase7", "phase7.json"), "Qwen2.5-3B")
    if not rows:
        return None
    for path in sorted(glob.glob(os.path.join(tables, "xmodel", "*", "phase7.json"))):
        key = os.path.basename(os.path.dirname(path))
        hf = (load_json(os.path.join(tables, "xmodel", key + "_model.json")) or {}).get("hf", key)
        rows += peak_rows(path, MODEL_LABEL.get(hf, hf.split("/")[-1]))[0]
    lru = next((r["lru"] for r in rows if r["model"] == "Qwen2.5-3B" and r["scenario"] == "stable"), None)
    return {"rows": rows, "off": off_peak(base), "lru_stable": lru}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("inputs", nargs="+", help="run directories, experiment folders or .json.gz bundles")
    p.add_argument("-o", "--out", default=os.path.join(HERE, "demo.html"))
    p.add_argument("--tables", default=os.path.join(REPO, "results", "tables"))
    p.add_argument("--template", default=os.path.join(HERE, "template.html"))
    a = p.parse_args()
    runs = find_runs(a.inputs)
    assert runs, "no finished runs found in " + ", ".join(a.inputs)
    data = {"win_s": WIN_S, "groups": build_groups(runs), "summary": build_summary(a.tables)}
    with open(a.template, encoding="utf-8") as f:
        page = f.read()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    assert "__DEMO_DATA__" in page
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(page.replace("__DEMO_DATA__", blob))
    for g in data["groups"]:
        for s in g["seeds"]:
            cells = ", ".join(f"{r['label']} {final_numbers(r)['goodput_req_s']:.2f} req/s"
                              for r in s["runs"])
            print(f"{g['label']} | trace {s['seed']}: {cells}")
    print(f"{len(runs)} runs -> {a.out} ({os.path.getsize(a.out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
