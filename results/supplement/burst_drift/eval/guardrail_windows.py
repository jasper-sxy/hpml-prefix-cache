"""Paired whole-run and event-window metrics for the midpoint guardrails.

See docs/guardrails.md. Raw request logs are required even for Phase 7 D.
"""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.metrics import tpot_ms

MODEL = "Qwen/Qwen2.5-3B-Instruct"
NEW = (("burst", 10), ("burst", 12), ("drift", 12))
OLD = (("drift", 14),)
SEEDS = (1, 2, 3)
POLICIES = ("lru", "ours")
DF_ENV = {"KV_EVICT_HALF_LIFE": 30, "KV_EVICT_QUEUE_PROTECT": 1, "KV_EVICT_DF_INHERIT": 1}
WINDOWS = ((-10, 0), (0, 10), (10, 20), (0, 20), (20, 40))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(root, points):
    expected = {f"{sc}_r{rate}_s{seed}_{pol}": (sc, rate, seed, pol)
                for sc, rate in points for seed in SEEDS for pol in POLICIES}
    found = {}
    for path in sorted(root.glob("*/experiment.json")):
        info = read(path)
        label = info["label"]
        if label not in expected or info["status"] != "done":
            continue
        if label in found:
            raise ValueError(f"{root}: duplicate completed run {label}")
        found[label] = path.parent
    missing = sorted(expected.keys() - found.keys())
    if missing:
        raise ValueError(f"{root}: missing completed runs {', '.join(missing)}")
    return {key: found[label] for label, key in expected.items()}


def check_fields(path, record, expected):
    for k, v in expected.items():
        if k not in record or record[k] != v:
            raise ValueError(f"{path}: expected {k}={v}, found {record.get(k)}")


def load_run(path, scenario, rate, seed, policy):
    exp = read(path / "experiment.json")
    cfg = exp["config"]
    check_fields(path, cfg, dict(model=MODEL, num_gpu_blocks=1600, block_size=16,
                                 prefix_caching=True, event_log=False, slo_ttft_ms=300,
                                 slo_tpot_ms=35, policy="lru" if policy == "lru" else "df",
                                 env={} if policy == "lru" else DF_ENV))
    meta = read(path / "trace_meta.json")
    args = meta["args"]
    check_fields(path, args, dict(model=MODEL, split="test", seed=seed, rate=rate,
                                  duration=300, prefix_len=1024, n_docs=80, alpha=0.9,
                                  max_tokens=64, oneoff_frac=0, drift_every=None,
                                  burst_at=0.5 if scenario == "burst" else None,
                                  drift_at=0.5 if scenario == "drift" else None))
    if scenario == "burst":
        check_fields(path, args, dict(burst_size=20, burst_window=5))
    event = args["duration"] * args[f"{scenario}_at"]
    with (path / "requests.jsonl").open(encoding="utf-8") as stream:
        requests = [json.loads(line) for line in stream]
    if len(requests) != meta["n_requests"] or any(r["req_id"] != i for i, r in enumerate(requests)):
        raise ValueError(f"{path}: incomplete or disordered request log")
    if scenario == "burst":
        burst = [r for r in requests if r["phase"] == "burst"]
        if len({r["doc_id"] for r in burst}) != 20 or len(burst) != 20 or any(
                not event <= r["scheduled_s"] <= event + 5 for r in burst):
            raise ValueError(f"{path}: incorrect burst timing or size")
    elif not {"before", "after"}.issubset({r["phase"] for r in requests}):
        raise ValueError(f"{path}: missing drift phases")

    summary = read(path / "summary.json")
    run = read(path / "run.json")
    signature = [(r["req_id"], r["scheduled_s"], r["doc_id"], r["qid"], r["phase"], r["prefix_len"])
                 for r in requests]
    pair_key = (cfg["trace"], exp.get("versions"), exp.get("gpu"), signature)
    metrics = windows(requests, event, scenario)
    # Validate the wall-time denominator and SLO against the original runner.
    check_fields(path, summary, dict(n_requests=len(requests),
                                     goodput_req_s=round(metrics["full"]["goodput_req_s"], 3)))
    details = dict(path=str(path), event_s=event, preemptions=summary.get("preemptions"),
                   lag_p99_ms=run.get("send_lag_ms_p99"), windows=metrics)
    return pair_key, details


def met_slo(r):
    if not r["ok"]:
        return False
    tpot = tpot_ms(r)
    return r["ttft_ms"] <= 300 and (tpot is None or tpot <= 35)


def metrics(rows, seconds, rate_key):
    if not rows or seconds <= 0:
        raise ValueError("empty interval or invalid duration")
    ok = [r for r in rows if r["ok"]]
    if not ok or any(r.get("cached_tokens") is None or not r.get("prompt_tokens") for r in ok):
        raise ValueError("hit rate unavailable: missing prompt-token details")
    good = sum(met_slo(r) for r in rows)
    cached = sum(r["cached_tokens"] for r in ok)
    prompt = sum(r["prompt_tokens"] for r in ok)
    return {"n": len(rows), "errors": len(rows) - len(ok), "slo_met": good,
            "slo_pct": 100 * good / len(rows), "cached_tokens": cached, "prompt_tokens": prompt,
            "hit_pct": 100 * cached / prompt, "seconds": seconds, rate_key: good / seconds}


def windows(rows, event, scenario):
    elapsed = max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows)
    out = {"full": metrics(rows, elapsed, "goodput_req_s")}
    # Pair the same scheduled arrivals even when the two servers finish at different times.
    for start, stop in WINDOWS:
        sub = [r for r in rows if event + start <= r["scheduled_s"] < event + stop]
        key = f"[{start},{stop})"
        out[key] = metrics(sub, stop - start, "good_arrivals_s")
        if scenario == "burst" and start == 0:
            regular = [r for r in sub if r["phase"] != "burst"]
            out[key + " regular"] = metrics(regular, stop - start, "good_arrivals_s")
    return out


def paired(values):
    before, after = zip(*values)
    delta = [b - a for a, b in values]
    return dict(lru=mean(before), ours=mean(after), delta=mean(delta), sd=stdev(delta),
                ahead=sum(d > 0 for d in delta), ties=sum(d == 0 for d in delta),
                behind=sum(d < 0 for d in delta), by_seed=delta)


def analyze(root, points):
    paths = collect(root, points)
    results = {}
    for scenario, rate in points:
        runs = []
        for seed in SEEDS:
            record = {"seed": seed}
            for policy in POLICIES:
                key = scenario, rate, seed, policy
                identity, record[policy] = load_run(paths[key], *key)
                if policy == "lru":
                    reference = identity
                elif identity != reference:
                    raise ValueError(f"{key}: traces or environments differ between policies")
            runs.append(record)

        summary = {}
        for window in runs[0]["lru"]["windows"]:
            rate_key = "goodput_req_s" if window == "full" else "good_arrivals_s"
            summary[window] = {
                metric: paired([tuple(run[p]["windows"][window][metric] for p in POLICIES)
                                for run in runs])
                for metric in (rate_key, "hit_pct", "slo_pct")
            }
        results[f"{scenario}_r{rate}"] = dict(runs=runs, summary=summary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new", nargs="?", type=Path, help="results/raw/phase8_guardrails")
    parser.add_argument("--phase7-d", type=Path, help="results/raw/phase7_d for drift at 14 req/s")
    parser.add_argument("--out", type=Path, default=Path("results/tables/phase8/guardrails.json"))
    args = parser.parse_args()
    if not (args.new or args.phase7_d):
        parser.error("supply the new experiment directory, --phase7-d, or both")
    report = {}
    if args.new:
        report.update(analyze(args.new, NEW))
    if args.phase7_d:
        report.update(analyze(args.phase7_d, OLD))
    print("Rates are full-run goodput or SLO-meeting arrivals per window second.")
    print("point       window          LRU    ours    delta +/- SD    W/T/L   hit pp   SLO pp")
    for point, data in report.items():
        for key, row in data["summary"].items():
            r = row["goodput_req_s" if key == "full" else "good_arrivals_s"]
            print(f"{point:<11} {key:<15} {r['lru']:6.3f} {r['ours']:6.3f} "
                  f"{r['delta']:+7.3f} +/- {r['sd']:5.3f}  {r['ahead']}/{r['ties']}/{r['behind']}"
                  f"   {row['hit_pct']['delta']:+6.2f}   {row['slo_pct']['delta']:+6.2f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
