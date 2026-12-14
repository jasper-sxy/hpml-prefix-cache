"""Paired live Scheduler.schedule wall and thread CPU times. See docs/scheduler.md."""
import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs/phase8_scheduler.yaml"


def summarize(lines):
    cpu, wall = [], []
    last = None
    total = 0
    for line in lines:
        step, tokens, thread_ns, wall_ns = map(int, line.split("\t"))
        if (last is not None and step != last + 1) or min(tokens, thread_ns, wall_ns) < 0:
            raise ValueError("noncontiguous steps or invalid timing")
        last = step
        total += 1
        if tokens:
            cpu.append(thread_ns / 1000)
            wall.append(wall_ns / 1000)
    if not cpu:
        raise ValueError("no steps with scheduled tokens")
    stats = {"calls": total, "active_calls": len(cpu)}
    for key, values in (("cpu", cpu), ("wall", wall)):
        stats[key + "_mean_us"] = mean(values)
        stats[key + "_median_us"] = median(values)
        stats[key + "_p99_us"] = sorted(values)[int(.99 * (len(values) - 1))]
    return stats


def analyze(root):
    cfg = yaml.safe_load(CONFIG.read_text())
    expected = {r["label"]: {**cfg["defaults"], **r} for r in cfg["runs"]}
    runs, identities = {}, {}
    for path in root.glob("*/experiment.json"):
        info = json.loads(path.read_text())
        name = info["label"]
        if name not in expected or info["status"] != "done":
            continue
        if name in runs:
            raise ValueError(f"duplicate completed run {name}")
        c = info["config"]
        if any(c.get(k) != v for k, v in expected[name].items()) or c.get("event_log"):
            raise ValueError(f"configuration mismatch for {name}")
        identities[name] = (info.get("gpu"), info.get("versions"), c["trace"])
        with (path.parent / "scheduler_timing.tsv").open() as log:
            runs[name] = summarize(log)
    if expected.keys() != runs.keys():
        raise ValueError(f"missing runs {sorted(expected.keys() - runs.keys())}")
    pairs = []
    for seed in (1, 2, 3):
        base, ours = [f"stable_r12_s{seed}_{p}" for p in ("lru", "ours")]
        if identities[base] != identities[ours]:
            raise ValueError(f"unmatched trace or environment for seed {seed}")
        pairs.append({k: runs[ours][k] - runs[base][k] for k in runs[base] if k.endswith("_us")})
    summary = {}
    for metric in pairs[0]:
        deltas = [row[metric] for row in pairs]
        summary[metric] = {"by_seed": deltas, "mean": mean(deltas), "sd": stdev(deltas)}
    return {"runs": runs, "df_minus_lru": summary}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(analyze(p.parse_args().root), indent=2))
