"""Phase 7.6: does the gain carry over to other models? LRU against ours on three more models.

The policy only sees which 16-token blocks requests ask for. With the same documents, seeds and
1600 blocks, every model faces the same block access pattern; what changes is the cost of a miss
(prefill compute), the KV size per token and the decode speed, hence the SLO and the load at
which the server saturates. So each model gets its own SLO (same rule as Phase 3.1) and its own
rate sweep, then the Phase 7 design (test traces, 3 seeds, paired) with LRU and ours only.

    python scripts/xmodel.py prep <key>          download, document pool, dev traces, SQuAD set (CPU)
    python scripts/xmodel.py configs <key>       configs/xmodel_<key>_{check,knee}.yaml
    python scripts/xmodel.py knee <key>          SLO from the calibration run; LRU goodput per rate
    python scripts/xmodel.py main <key> S1,S2,S3 O1,O2,O3   test traces + configs/xmodel_<key>_main.yaml
    python scripts/xmodel.py report [keys...]    tables per model (Phase 7 report tool), SQuAD, cross-model table
    python scripts/xmodel.py summary             what each model needs

Batch 1 per model: _check (2 runs with the event log: LRU and ours, replayed in the simulator,
must be IDENTICAL; the LRU log also predicts ours' hit rate) and _knee (caching off at 1 req/s
for the SLO, then LRU over a wide rate range on dev traces). Batch 2: _main.
"""
import glob
import json
import math
import os
import subprocess
import sys

MODELS = {  # key -> HF repo, dev-trace sweep for LRU (req/s), rate for the event-log check
    "phi4mini": {"hf": "microsoft/Phi-4-mini-instruct",
                 "stable": [6, 8, 10, 12], "oneoff": [4, 6, 8, 10], "check": 8},
    "qwen7b": {"hf": "Qwen/Qwen2.5-7B-Instruct",
               "stable": [3, 4, 5, 6, 7], "oneoff": [2, 3, 4, 5], "check": 4},
    "llama3b": {"hf": "meta-llama/Llama-3.2-3B-Instruct",
                "stable": [8, 10, 12, 14], "oneoff": [6, 8, 10], "check": 10},
}
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"  # the main model (Phases 1-7)
BLOCKS = 1600
SEEDS = [1, 2, 3]
OURS_ENV = {"KV_EVICT_HALF_LIFE": 30, "KV_EVICT_QUEUE_PROTECT": 1, "KV_EVICT_DF_INHERIT": 1}
MIN_PER_RUN = 7.5  # minutes, including server start-up


def slug(hf):
    return hf.replace("/", "__")


def trace_path(hf, rate, oneoff, split="dev", seed=0):
    part = "_oneoff0.3" if oneoff else ""
    sp = "" if split == "dev" else f"_{split}"
    return f"workload/traces/{slug(hf)}/L1024_a0.9_r{float(rate)}_T300{part}{sp}_s{seed}.jsonl"


def make_trace(hf, rate, oneoff, split="dev", seed=0):
    t = trace_path(hf, rate, oneoff, split, seed)
    if os.path.exists(t):
        return t
    args = ["--model", hf, "--rate", str(rate), "--split", split, "--seed", str(seed)]
    if oneoff:
        args += ["--oneoff-frac", "0.3"]
    subprocess.run([sys.executable, "workload/make_trace.py"] + args, check=True, stdout=subprocess.DEVNULL)
    assert os.path.exists(t), f"make_trace did not write {t}"
    print("  built", t)
    return t


def kv_bytes_per_token(cfg):
    layers = cfg["num_hidden_layers"]
    heads = cfg.get("num_key_value_heads", cfg["num_attention_heads"])
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    return 2 * layers * heads * hd * 2  # K and V, bf16


def prep(key):
    m = MODELS[key]
    hf = m["hf"]
    from huggingface_hub import snapshot_download
    print(f"== {key}: {hf}")
    path = snapshot_download(hf, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt",
                                                 "*.tiktoken", "tokenizer*"])
    cfg = json.load(open(os.path.join(path, "config.json")))
    nparams = None
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        nparams = json.load(open(idx)).get("metadata", {}).get("total_size")
    info = {k: cfg.get(k) for k in ("architectures", "num_hidden_layers", "num_attention_heads",
                                    "num_key_value_heads", "head_dim", "hidden_size", "sliding_window",
                                    "use_sliding_window", "layer_types", "torch_dtype", "vocab_size")}
    if isinstance(info["layer_types"], list):
        info["layer_types"] = sorted(set(info["layer_types"]))
    info["kv_kb_per_token"] = kv_bytes_per_token(cfg) / 1024
    info["weights_gb"] = round(nparams / 1e9, 2) if nparams else None
    print("  config:", json.dumps(info))
    os.makedirs("results/tables/xmodel", exist_ok=True)
    json.dump(dict(info, hf=hf), open(f"results/tables/xmodel/{key}_model.json", "w"), indent=1)

    data = f"workload/data/{slug(hf)}"
    if not os.path.exists(f"{data}/docs_oneoff_test.jsonl"):
        subprocess.run([sys.executable, "workload/build_doc_pool.py", "--model", hf, "--n-oneoff", "4000"],
                       check=True)
    base = f"workload/data/{slug(BASE_MODEL)}"
    for split in ("dev", "test"):
        mine = [json.loads(line)["title"] for line in open(f"{data}/docs_{split}.jsonl")]
        ref = [json.loads(line)["title"] for line in open(f"{base}/docs_{split}.jsonl")]
        same = sum(a == b for a, b in zip(mine, ref))
        print(f"  {split} documents: {len(mine)}, same article at the same position as {BASE_MODEL}: "
              f"{same}/{len(ref)}")

    os.makedirs(f"workload/traces/{slug(hf)}", exist_ok=True)
    make_trace(hf, 1, False)  # SLO calibration
    for r in m["stable"]:
        make_trace(hf, r, False)
    for r in m["oneoff"]:
        make_trace(hf, r, True)
    make_trace(hf, m["check"], False)
    qa = f"eval/qa_squad_n50_{key}.json"
    if not os.path.exists(qa):
        subprocess.run([sys.executable, "eval/build_qa_set.py", "--model", hf, "--qa-out", qa], check=True)
    print(f"  ready: {key}")


def write(path, name, desc, runs, defaults):
    import yaml
    cfg = {"name": name, "defaults": defaults, "runs": runs}
    with open(path, "w") as f:
        f.write(f"# {desc}\n# Generated by scripts/xmodel.py (edit that file, not this one). "
                f"{len(runs)} runs, about {len(runs) * MIN_PER_RUN / 60:.1f} h.\n")
        f.write(f"name: {name}\n")
        f.write(yaml.safe_dump({"defaults": defaults}, sort_keys=False, default_flow_style=None))
        f.write("runs:\n")
        for r in runs:
            f.write("- " + yaml.safe_dump(r, sort_keys=False, default_flow_style=True, width=10000).strip() + "\n")
    assert yaml.safe_load(open(path)) == cfg
    print(f"wrote {path}: {len(runs)} runs")


def configs(key):
    m = MODELS[key]
    hf = m["hf"]
    d = {"model": hf, "num_gpu_blocks": BLOCKS, "prefix_caching": True}
    c = m["check"]
    tr = trace_path(hf, c, False)
    write(f"configs/xmodel_{key}_check.yaml", f"xmodel_{key}_check",
          f"Phase 7.6 {key}: event log on, LRU and ours at {c} req/s (dev trace); replay must be IDENTICAL",
          [{"label": f"stable_r{c}_lru", "trace": tr, "policy": "lru", "event_log": True},
           {"label": f"stable_r{c}_df30qi", "trace": tr, "policy": "df", "env": dict(OURS_ENV), "event_log": True}], d)
    runs = [{"label": "calib_off_r1", "trace": trace_path(hf, 1, False), "prefix_caching": False}]
    runs += [{"label": f"stable_r{r}_lru", "trace": trace_path(hf, r, False), "policy": "lru"} for r in m["stable"]]
    runs += [{"label": f"oneoff30_r{r}_lru", "trace": trace_path(hf, r, True), "policy": "lru"} for r in m["oneoff"]]
    write(f"configs/xmodel_{key}_knee.yaml", f"xmodel_{key}_knee",
          f"Phase 7.6 {key}: SLO calibration (caching off, 1 req/s) and LRU rate sweep on dev traces", runs, d)


def runs_of(exp):
    out = {}
    for f in sorted(glob.glob(f"results/raw/{exp}/*/summary.json")):
        d = os.path.dirname(f)
        out[json.load(open(os.path.join(d, "experiment.json")))["label"]] = d  # latest wins
    return out


def slo_rule(ttft_p50, tpot_p50):
    """Phase 3.1's rule: about 3x the low-load, caching-off median, rounded up (TTFT to 50 ms,
    TPOT to 5 ms). Gives 300 / 35 ms for Qwen2.5-3B (medians 96.6 / 11.0 ms)."""
    return 50 * math.ceil(3 * ttft_p50 / 50), 5 * math.ceil(3 * tpot_p50 / 5)


def knee(key):
    runs = runs_of(f"xmodel_{key}_knee")
    assert "calib_off_r1" in runs, "the calibration run (calib_off_r1) has not finished"
    s = json.load(open(os.path.join(runs["calib_off_r1"], "summary.json")))
    ttft, tpot = s["ttft_ms"]["p50"], s["tpot_ms"]["p50"]
    slo_ttft, slo_tpot = slo_rule(ttft, tpot)
    print(f"{key}: caching off, 1 req/s: TTFT p50 {ttft} ms, TPOT p50 {tpot} ms -> SLO {slo_ttft} / {slo_tpot} ms")
    json.dump({"ttft_p50": ttft, "tpot_p50": tpot, "slo_ttft_ms": slo_ttft, "slo_tpot_ms": slo_tpot},
              open(f"results/tables/xmodel/{key}_slo.json", "w"), indent=1)
    dirs = [d for lab, d in runs.items() if lab != "calib_off_r1"]
    subprocess.run([sys.executable, "client/metrics.py", *dirs, "--slo-ttft-ms", str(slo_ttft),
                    "--slo-tpot-ms", str(slo_tpot)], check=True, stdout=subprocess.DEVNULL)
    lines = [f"# {key}: LRU on dev traces, 1600 blocks, SLO {slo_ttft} / {slo_tpot} ms", "",
             "| scenario | rate | goodput | SLO met | token hit rate | TTFT p50 / p99 | TPOT p50 |",
             "|---|---|---|---|---|---|---|"]
    for scen in ("stable", "oneoff30"):
        for r in MODELS[key]["stable" if scen == "stable" else "oneoff"]:
            d = runs.get(f"{scen}_r{r}_lru")
            if not d:
                lines.append(f"| {scen} | {r} | (missing) | | | | |")
                continue
            s = json.load(open(os.path.join(d, "summary.json")))
            lines.append(f"| {scen} | {r} | {s['goodput_req_s']:.2f} | {s['slo_attainment']:.3f} | "
                         f"{s.get('token_hit_rate_server', 0):.3f} | {s['ttft_ms']['p50']:.0f} / {s['ttft_ms']['p99']:.0f} | "
                         f"{s['tpot_ms']['p50']:.1f} |")
    out = f"results/tables/xmodel/{key}_knee.md"
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main_cfg(key, stable, oneoff):
    m = MODELS[key]
    hf = m["hf"]
    slo = json.load(open(f"results/tables/xmodel/{key}_slo.json"))
    d = {"model": hf, "num_gpu_blocks": BLOCKS, "prefix_caching": True,
         "slo_ttft_ms": slo["slo_ttft_ms"], "slo_tpot_ms": slo["slo_tpot_ms"]}
    runs = []
    for scen, rates, oo in (("stable", stable, False), ("oneoff30", oneoff, True)):
        for r in rates:
            for sd in SEEDS:  # LRU and ours back to back on the same trace
                tr = make_trace(hf, r, oo, "test", sd)
                runs.append({"label": f"{scen}_r{r:g}_s{sd}_lru", "trace": tr, "policy": "lru"})
                runs.append({"label": f"{scen}_r{r:g}_s{sd}_ours", "trace": tr, "policy": "df", "env": dict(OURS_ENV)})
    qa_base = trace_path(hf, stable[0], False)  # dev trace at the lowest main rate, as in Phase 3.5
    qa_trace = f"workload/traces/{slug(hf)}/qa_squad_n50_mix_" + os.path.basename(qa_base)
    if not os.path.exists(qa_trace):
        make_trace(hf, stable[0], False)
        subprocess.run([sys.executable, "eval/build_qa_set.py", "--model", hf, "--qa-out",
                        f"eval/qa_squad_n50_{key}.json", "--mix-base", qa_base], check=True)
    for lab, pol, env in (("lru", "lru", None), ("ours", "df", OURS_ENV)):
        r = {"label": f"qa_mix_r{stable[0]:g}_s0_{lab}", "trace": qa_trace, "policy": pol}
        if env:
            r["env"] = dict(env)
        runs.append(r)
    write(f"configs/xmodel_{key}_main.yaml", f"xmodel_{key}_main",
          f"Phase 7.6 {key}: LRU vs ours, test traces, 3 seeds, stable {stable} and 30% one-off {oneoff} req/s, "
          f"SLO {slo['slo_ttft_ms']} / {slo['slo_tpot_ms']} ms; SQuAD", runs, d)


def qa_cell(score_output):
    """'LRU / ours' accuracy from eval/score_qa.py's output (runs qa_mix_..._lru / _ours)."""
    acc = {}
    for line in score_output.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("qa_mix") and len(parts) > 2:
            acc["ours" if "_ours_" in parts[0] else "lru"] = parts[2]
    return f"{acc.get('lru', '-')} / {acc.get('ours', '-')}"


def report(keys):
    """Per model: the Phase 7 tables and figures for its main runs, SQuAD accuracy; then one
    cross-model table with Qwen2.5-3B (Phase 7) as the first row."""
    rows = []
    p7 = json.load(open("results/tables/phase7/phase7.json"))["peaks"]
    qwen3b = {"name": "Qwen2.5-3B (Phase 7)", "kv": 36.0, "w": 6.2, "slo": "300 / 35", "peaks": p7,
              "qa": qa_cell(open("results/tables/phase7/qa_accuracy.txt").read())}
    rows.append(qwen3b)
    names = {"llama3b": "Llama-3.2-3B", "phi4mini": "Phi-4-mini (3.8B)", "qwen7b": "Qwen2.5-7B"}
    for k in keys:
        exp = f"results/raw/xmodel_{k}_main"
        if not os.path.isdir(exp):
            print(f"{k}: no main runs yet")
            continue
        t, fig = f"results/tables/xmodel/{k}", f"results/figures/xmodel/{k}"
        subprocess.run([sys.executable, "eval/phase7_report.py", exp, "--tables", t, "--figures", fig],
                       check=True, stdout=subprocess.DEVNULL)
        qa = subprocess.run([sys.executable, "eval/score_qa.py", "--qa", f"eval/qa_squad_n50_{k}.json", exp],
                            capture_output=True, text=True).stdout
        open(f"{t}/qa_accuracy.txt", "w").write(qa)
        m = json.load(open(f"results/tables/xmodel/{k}_model.json"))
        slo = json.load(open(f"results/tables/xmodel/{k}_slo.json"))
        rows.append({"name": names.get(k, k), "kv": m["kv_kb_per_token"], "w": m["weights_gb"],
                     "slo": f"{slo['slo_ttft_ms']} / {slo['slo_tpot_ms']}",
                     "peaks": json.load(open(f"{t}/phase7.json"))["peaks"],
                     "qa": qa_cell(qa)})

    def cell(pk, scen):
        try:
            lru, ours = pk[scen]["lru"], pk[scen]["ours"]
        except KeyError:
            return "-", "-", "-"
        ch = ours["change_vs_lru_pct"]
        wins = sum(c > 0 for c in ch)
        sd = (sum((c - sum(ch) / len(ch)) ** 2 for c in ch) / (len(ch) - 1)) ** 0.5 if len(ch) > 1 else 0
        return (f"{lru['peak_mean']:.2f} -> {ours['peak_mean']:.2f}",
                f"{sum(ch) / len(ch):+.1f} ± {sd:.1f}% ({wins}/{len(ch)})",
                f"{lru['hit_mean']:.3f} -> {ours['hit_mean']:.3f}")
    lines = ["# Cross-model: peak goodput, LRU against ours (1600 blocks, test traces, 3 seeds, paired)", "",
             "| model | KV per token (KB) | weights (GB) | SLO TTFT / TPOT (ms) | scenario | peak goodput LRU -> ours (req/s) | change (traces ahead) | token hit rate LRU -> ours | SQuAD LRU / ours |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for i, scen in enumerate(("stable", "oneoff30")):
            g, ch, h = cell(r["peaks"], scen)
            head = f"| {r['name']} | {r['kv']:.0f} | {r['w']} | {r['slo']} |" if i == 0 else "| | | | |"
            lines.append(f"{head} {'stable' if scen == 'stable' else '30% one-off'} | {g} | {ch} | {h} | {r['qa'] if i == 0 else ''} |")
    os.makedirs("results/tables/xmodel", exist_ok=True)
    open("results/tables/xmodel/cross_model.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    a = sys.argv[1:]
    if not a or a[0] == "summary":
        for k, m in MODELS.items():
            n1 = 2 + 1 + len(m["stable"]) + len(m["oneoff"])
            print(f"{k:9s} {m['hf']:34s} batch 1: {n1} runs (~{n1 * MIN_PER_RUN / 60:.1f} h); "
                  f"batch 2: 2 x 3 rates x 2 policies x 3 seeds + 2 SQuAD = 38 runs (~{38 * MIN_PER_RUN / 60:.1f} h)")
    elif a[0] == "prep":
        prep(a[1])
    elif a[0] == "configs":
        configs(a[1])
    elif a[0] == "knee":
        knee(a[1])
    elif a[0] == "report":
        report(a[1:] or list(MODELS))
    elif a[0] == "main":
        main_cfg(a[1], [float(x) for x in a[2].split(",")], [float(x) for x in a[3].split(",")])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
