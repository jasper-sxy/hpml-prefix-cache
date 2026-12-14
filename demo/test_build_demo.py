"""Tests for demo/build_demo.py on small synthetic runs (no GPU, no recorded data needed).

    python -m pytest -q demo/test_build_demo.py
"""
import gzip
import json
import os
import random
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "client"))
import build_demo as bd  # noqa: E402
import metrics  # noqa: E402

FIELDS = ["req_id", "scheduled_s", "start_s", "end_s", "phase", "doc_id", "qid", "prefix_len", "ok",
          "send_lag_ms", "e2e_ms", "ttft_ms", "n_chunks", "cached_tokens", "prompt_tokens",
          "completion_tokens"]


def fake_requests(seed, hit_prob, duration=60.0, rate=8.0, drift=True):
    """Same arrivals for a given seed; hit_prob only changes what the policy would change."""
    arrivals, outcome = random.Random(seed), random.Random(seed * 1000 + int(hit_prob * 100))
    reqs, t = [], 0.0
    while True:
        t += arrivals.expovariate(rate)
        if t >= duration:
            break
        doc = min(int(arrivals.paretovariate(1.2)) - 1, 19) + 100
        hit = outcome.random() < hit_prob
        ttft = (60 if hit else 130) + outcome.random() * 260
        e2e = ttft + 63 * (12 + outcome.random() * 30)
        reqs.append({"req_id": len(reqs), "scheduled_s": round(t, 4), "start_s": round(t + 0.001, 4),
                     "end_s": round(t + 0.001 + e2e / 1000, 4),
                     "phase": "after" if drift and t >= duration / 2 else "before",
                     "doc_id": doc, "qid": arrivals.randrange(5), "prefix_len": 1024, "ok": True,
                     "send_lag_ms": 1.0, "e2e_ms": round(e2e, 3), "ttft_ms": round(ttft, 3),
                     "n_chunks": 64, "cached_tokens": 1024 if hit else 0, "prompt_tokens": 1042,
                     "completion_tokens": 64})
    reqs[3].update(ok=False, ttft_ms=None, n_chunks=0, completion_tokens=None, cached_tokens=None,
                   prompt_tokens=None)  # one failed request: counts as an arrival that missed the SLO
    return reqs


def parts(label, policy, seed, hit_prob, env=None, caching=True):
    cfg = {"model": "Qwen/Qwen2.5-3B-Instruct", "num_gpu_blocks": 1600, "prefix_caching": caching,
           "policy": policy, "env": env or {}, "slo_ttft_ms": 300, "slo_tpot_ms": 35, "label": label,
           "trace": f"workload/traces/x/L1024_a0.9_r8.0_T60_drift0.5_test_s{seed}.jsonl"}
    exp = {"experiment": "t", "label": label, "config": cfg, "gpu": "GPU", "git_commit": "abc1234",
           "versions": {"vllm_fork_commit": "def5678"}, "status": "done"}
    meta = {"args": {"model": cfg["model"], "prefix_len": 1024, "n_docs": 20, "alpha": 0.9, "rate": 8.0,
                     "duration": 60.0, "drift_at": 0.5, "drift_every": None, "burst_at": None,
                     "burst_size": 20, "oneoff_frac": 0.0, "seed": seed}}
    return exp, meta, fake_requests(seed, hit_prob)


def write_run_dir(root, label, policy, seed, hit_prob, series=None, **kw):
    exp, meta, reqs = parts(label, policy, seed, hit_prob, **kw)
    d = os.path.join(root, f"{label}_rep0_20260101-000000")
    os.makedirs(d)
    for name, obj in (("experiment.json", exp), ("trace_meta.json", meta), ("run.json", {"trace": exp["config"]["trace"]})):
        with open(os.path.join(d, name), "w") as f:
            json.dump(obj, f)
    with open(os.path.join(d, "requests.jsonl"), "w") as f:
        for r in reqs:
            f.write(json.dumps(dict(r, itl_ms=[], error=None, output_ids=[])) + "\n")
    if series:
        with open(os.path.join(d, "timeseries.jsonl"), "w") as f:
            for row in series:
                f.write(json.dumps(row) + "\n")
    return d


def write_bundle(root, label, policy, seed, hit_prob, **kw):
    exp, meta, reqs = parts(label, policy, seed, hit_prob, **kw)
    path = os.path.join(root, f"{label}_rep0_20260101-000000.json.gz")
    with gzip.open(path, "wt") as f:
        json.dump({"name": os.path.basename(path)[:-8], "experiment": exp, "trace_meta": meta, "run": {},
                   "fields": FIELDS, "requests": [[r[k] for k in FIELDS] for r in reqs]}, f)
    return path


OURS = {"KV_EVICT_HALF_LIFE": 30, "KV_EVICT_QUEUE_PROTECT": 1, "KV_EVICT_DF_INHERIT": 1}


def test_end_of_run_numbers_match_client_metrics(tmp_path):
    d = write_run_dir(str(tmp_path), "drift_r8_s1_lru", "lru", 1, 0.5)
    ref = metrics.summarize(d, 300.0, 35.0)
    run = bd.build_groups(bd.find_runs([d]))[0]["seeds"][0]["runs"][0]
    got = bd.final_numbers(run)
    assert got["goodput_req_s"] == pytest.approx(ref["goodput_req_s"], abs=1e-3)
    assert got["slo_attainment"] == pytest.approx(ref["slo_attainment"], abs=1e-4)
    assert got["cached_token_share"] == pytest.approx(ref["cached_token_share"], abs=1e-4)
    assert got["ttft_p99"] == pytest.approx(ref["ttft_ms"]["p99"], abs=0.06)
    assert sum(run["arr"]) == ref["n_requests"]


def test_bundle_and_run_directory_give_the_same_numbers(tmp_path):
    a, b = tmp_path / "dirs", tmp_path / "bundles"
    a.mkdir(), b.mkdir()
    write_run_dir(str(a), "drift_r8_s1_ours", "df", 1, 0.7, env=OURS)
    write_bundle(str(b), "drift_r8_s1_ours", "df", 1, 0.7, env=OURS)
    ga, gb = bd.build_groups(bd.find_runs([str(a)])), bd.build_groups(bd.find_runs([str(b)]))
    assert ga == gb


def test_runs_are_grouped_by_trace_and_ordered_by_policy(tmp_path):
    root = str(tmp_path)
    for seed in (2, 1):
        write_run_dir(root, f"drift_r8_s{seed}_ours", "df", seed, 0.7, env=OURS)
        write_run_dir(root, f"drift_r8_s{seed}_lru", "lru", seed, 0.5)
        write_run_dir(root, f"drift_r8_s{seed}_off", None, seed, 0.0, caching=False)
    groups = bd.build_groups(bd.find_runs([root]))
    assert len(groups) == 1
    g = groups[0]
    assert g["label"] == "Popularity drift at 30 s, 8 req/s"
    assert g["event"] == {"t": 30.0, "label": "popularity re-ranked"}
    assert [s["seed"] for s in g["seeds"]] == [1, 2]
    assert [r["policy"] for r in g["seeds"][0]["runs"]] == ["off", "lru", "ours"]
    lru, ours = g["seeds"][0]["runs"][1:]
    assert lru["arr"] == ours["arr"]  # same trace, so the same arrivals every second
    assert sum(ours["cached"]) > sum(lru["cached"])
    nb = g["duration"] // bd.WIN_S
    assert len(lru["heat_p"]) == (g["n_rows"] + 1) * nb
    assert sum(lru["heat_p"]) == sum(lru["prompt"])  # every prompt token lands in one cell
    before = nb // 2  # rows are ranked by requests before the drift
    assert sum(lru["heat_p"][:before]) >= sum(lru["heat_p"][nb:nb + before])
    assert g["n_rows"] == 20 and all(len(r["heat_p"]) == 21 * nb for s in g["seeds"] for r in s["runs"])


def test_policy_key():
    assert bd.policy_key({"prefix_caching": False, "policy": "lru"}) == "off"
    assert bd.policy_key({"policy": None}) == "lru"
    assert bd.policy_key({"policy": "df", "env": OURS}) == "ours"
    assert bd.policy_key({"policy": "df", "env": dict(OURS, KV_EVICT_HALF_LIFE="inf")}) == "ours_lfu"
    assert bd.policy_key({"policy": "df", "env": dict(OURS, KV_EVICT_QUEUE_PROTECT=0)}) == "ours_noqueue"
    assert bd.policy_key({"policy": "slru"}) == "slru"


def test_kv_usage_comes_from_the_server_samples(tmp_path):
    series = [{"t_s": t + 0.5, "kv_cache_usage_perc": 0.25 if t < 30 else 0.5} for t in range(60)]
    d = write_run_dir(str(tmp_path), "drift_r8_s1_lru", "lru", 1, 0.5, series=series)
    run = bd.build_groups(bd.find_runs([d]))[0]["seeds"][0]["runs"][0]
    assert run["kv"][0] == 400 and run["kv"][-1] == 800 and len(run["kv"]) == 60


def test_page_is_written_with_the_data_embedded(tmp_path):
    write_run_dir(str(tmp_path), "drift_r8_s1_lru", "lru", 1, 0.5)
    out = str(tmp_path / "demo.html")
    subprocess.run([sys.executable, os.path.join(HERE, "build_demo.py"), str(tmp_path), "-o", out],
                   check=True, capture_output=True)
    page = open(out, encoding="utf-8").read()
    assert "__DEMO_DATA__" not in page
    blob = page.split('<script id="demo-data" type="application/json">')[1].split("</script>")[0]
    data = json.loads(blob)
    assert data["groups"][0]["seeds"][0]["runs"][0]["policy"] == "lru"
