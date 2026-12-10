"""Phase 7: the held-out experiment matrix, in one place.

Every Phase 7 run uses traces built from the *test* documents (never used for tuning), with three
trace seeds (1, 2, 3) as the three repetitions: same scenario, rate and seed for every policy, so
policies are compared on identical request sequences.

    python scripts/phase7_matrix.py traces      # build the missing traces (needs the tokenizer)
    python scripts/phase7_matrix.py configs     # write configs/phase7_*.yaml
    python scripts/phase7_matrix.py summary     # print the matrix and run counts

Parts (report section in brackets):
  A  stable, 1600 blocks, 4 rates x 4 policies x 3 seeds           [Table 3, Figures 3-4]
  B  30% one-off, 1600 blocks, 4 rates x 4 policies x 3 seeds      [Table 3, Figures 3-4]
  C  800 blocks: stable and 30% one-off, 3 rates each              [Table 3]
  D  drift (guardrail) at 14 req/s; caching off (reference);       [Table 3, Table 5b, Table 9]
     GPU ablation of our method; SQuAD with the final method
  E  added after A-D: 30% one-off 800 blocks at 8 req/s (its peak   [Table 3, Table 5b]
     sat at the top rate, 7); popularity re-ranked every 60 s, the
     case where decay matters in the simulator: 4 policies + LFU
Rates bracket LRU's knee from Phase 3.3 (busy / near collapse) and go one step past it, so the
peak goodput of a policy that moves the knee is still inside the sweep.
"""
import os
import subprocess
import sys

MODEL = "Qwen/Qwen2.5-3B-Instruct"
TR = "workload/traces/Qwen__Qwen2.5-3B-Instruct/"
SEEDS = [1, 2, 3]
POLICIES = {  # label -> (policy, env)
    "lru": ("lru", None),
    "slru75": ("slru", {"KV_EVICT_SLRU_FRAC": 0.75}),
    "s3fifo": ("s3fifo", {"KV_EVICT_S3FIFO_THRESHOLD": 1}),
    "ours": ("df", {"KV_EVICT_HALF_LIFE": 30, "KV_EVICT_QUEUE_PROTECT": 1, "KV_EVICT_DF_INHERIT": 1}),
}
ABLATION = {  # our method with one part changed
    "ours_noqueue": ("df", {"KV_EVICT_HALF_LIFE": 30, "KV_EVICT_QUEUE_PROTECT": 0, "KV_EVICT_DF_INHERIT": 1}),
    "ours_lfu": ("df", {"KV_EVICT_HALF_LIFE": "inf", "KV_EVICT_QUEUE_PROTECT": 1, "KV_EVICT_DF_INHERIT": 1}),
}
# scenario -> (trace flags, name part, blocks, rates)
SCEN = {
    "stable": ("", "", 1600, [12, 14, 15, 16]),
    "oneoff30": ("--oneoff-frac 0.3", "_oneoff0.3", 1600, [8, 10, 11, 12]),
    "b800_stable": ("", "", 800, [6, 8, 9]),
    "b800_oneoff30": ("--oneoff-frac 0.3", "_oneoff0.3", 800, [4, 6, 7]),
    "drift": ("--drift-at 0.5", "_drift0.5", 1600, [14]),
    "drift60": ("--drift-every 60", "_driftevery60", 1600, [14]),  # part E
}
# Part E (added after A-D): rates beyond the first sweep, where a peak sat at the top rate
EXTRA_RATES = {"b800_oneoff30": [8]}
OFF = {"off": [(1600, [6, 8]), (800, [4, 6])]}       # caching off: stable traces
ABL_POINTS = [("stable", 14), ("oneoff30", 10)]
ABL_E = [("drift60", 14, "ours_lfu")]  # part E: decay where popularity changes every 60 s
QA_TRACE = TR + "qa_squad_n50_mix_L1024_a0.9_r12.0_T300_s0.jsonl"  # same as Phases 3.5 / 6.4


def trace(scen, rate, seed):
    flags, part, _, _ = SCEN[scen]
    return f"{TR}L1024_a0.9_r{float(rate)}_T300{part}_test_s{seed}.jsonl", flags


def run(label, blocks, pol, env, tr, caching=True):
    r = {"label": label, "num_gpu_blocks": blocks, "trace": tr}
    if not caching:
        r["prefix_caching"] = False
    else:
        r["policy"] = pol
        if env:
            r["env"] = env
    return r


def parts():
    out = {"a": [], "b": [], "c": [], "d": [], "e": []}
    which = {"stable": "a", "oneoff30": "b", "b800_stable": "c", "b800_oneoff30": "c", "drift": "d", "drift60": "e"}
    for scen, rate in [(sc, r) for sc in EXTRA_RATES for r in EXTRA_RATES[sc]]:
        for seed in SEEDS:
            tr, _ = trace(scen, rate, seed)
            for lab, (pol, env) in POLICIES.items():
                out["e"].append(run(f"{scen}_r{rate}_s{seed}_{lab}", SCEN[scen][2], pol, env, tr))
    for scen, (_, _, blocks, rates) in SCEN.items():
        for rate in rates:
            for seed in SEEDS:  # policies back to back on the same trace
                tr, _ = trace(scen, rate, seed)
                for lab, (pol, env) in POLICIES.items():
                    out[which[scen]].append(run(f"{scen}_r{rate}_s{seed}_{lab}", blocks, pol, env, tr))
    for blocks, rates in OFF["off"]:
        pre = "" if blocks == 1600 else "b800_"
        for rate in rates:
            for seed in SEEDS:
                tr, _ = trace("stable", rate, seed)
                out["d"].append(run(f"{pre}off_r{rate}_s{seed}_off", blocks, None, None, tr, caching=False))
    for scen, rate in ABL_POINTS:
        for seed in SEEDS:
            tr, _ = trace(scen, rate, seed)
            for lab, (pol, env) in ABLATION.items():
                out["d"].append(run(f"abl_{scen}_r{rate}_s{seed}_{lab}", 1600, pol, env, tr))
    for scen, rate, lab in ABL_E:
        for seed in SEEDS:
            tr, _ = trace(scen, rate, seed)
            pol, env = ABLATION[lab]
            out["e"].append(run(f"abl_{scen}_r{rate}_s{seed}_{lab}", SCEN[scen][2], pol, env, tr))
    for lab in ("lru", "ours"):
        pol, env = POLICIES[lab]
        out["d"].append(run(f"qa_mix_r12_s0_{lab}", 1600, pol, env, QA_TRACE))
    return out


def needed_traces():
    seen = {}
    for p in parts().values():
        for r in p:
            if "qa_squad" in r["trace"]:
                continue
            seen[r["trace"]] = None
    cmds = []
    for scen, (flags, part, _, rates) in SCEN.items():
        for rate in rates + EXTRA_RATES.get(scen, []):
            for seed in SEEDS:
                tr, _ = trace(scen, rate, seed)
                cmds.append((tr, f"--split test --seed {seed} --rate {rate} {flags}".strip()))
    for _, rates in OFF["off"]:
        for rate in rates:
            for seed in SEEDS:
                tr, _ = trace("stable", rate, seed)
                cmds.append((tr, f"--split test --seed {seed} --rate {rate}"))
    uniq = {}
    for tr, c in cmds:
        uniq.setdefault(tr, c)
    assert set(uniq) == set(seen)
    return uniq


DESC = {
    "a": "stable, 1600 blocks: 4 rates x 4 policies x 3 seeds",
    "b": "30% one-off, 1600 blocks: 4 rates x 4 policies x 3 seeds",
    "c": "800 blocks, stable and 30% one-off: 3 rates each x 4 policies x 3 seeds",
    "e": "added runs: 30% one-off 800 blocks at 8 req/s; popularity re-ranked every 60 s (4 policies + LFU)",
    "d": "drift guardrail, caching off, GPU ablation of our method, SQuAD with the final method",
}


def write_configs():
    import yaml
    for k, runs in parts().items():
        cfg = {"name": f"phase7_{k}",
               "defaults": {"model": MODEL, "prefix_caching": True},
               "runs": runs}
        path = f"configs/phase7_{k}.yaml"
        with open(path, "w") as f:
            f.write(f"# Phase 7 part {k.upper()}: {DESC[k]}.\n"
                    f"# Generated by scripts/phase7_matrix.py (edit that file, not this one). "
                    f"{len(runs)} runs, about {len(runs) * 6.5 / 60:.1f} h.\n")
            f.write(f"name: phase7_{k}\n")
            f.write(yaml.safe_dump({"defaults": cfg["defaults"]}, sort_keys=False, default_flow_style=None))
            f.write("runs:\n")
            for r in runs:  # one line per run, no YAML anchors
                f.write("- " + yaml.safe_dump(dict(r), sort_keys=False, default_flow_style=True,
                                              width=10000).strip() + "\n")
        assert yaml.safe_load(open(path)) == cfg, path
        print(f"wrote {path}: {len(runs)} runs")


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if what == "summary":
        total = 0
        for k, runs in parts().items():
            print(f"part {k.upper()}: {len(runs):3d} runs, ~{len(runs) * 6.5 / 60:.1f} h  {DESC[k]}")
            total += len(runs)
        print(f"total: {total} runs, ~{total * 6.5 / 60:.1f} h; {len(needed_traces())} test traces")
    elif what == "configs":
        write_configs()
    elif what == "traces":
        todo = [(t, c) for t, c in needed_traces().items() if not os.path.exists(t)]
        print(f"{len(needed_traces()) - len(todo)} traces present, {len(todo)} to build")
        for i, (t, c) in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {t}")
            subprocess.run([sys.executable, "workload/make_trace.py", "--model", MODEL] + c.split(),
                           check=True, stdout=subprocess.DEVNULL)
            assert os.path.exists(t), f"make_trace did not write {t}"
    else:
        sys.exit("usage: phase7_matrix.py [summary|configs|traces]")


if __name__ == "__main__":
    main()
