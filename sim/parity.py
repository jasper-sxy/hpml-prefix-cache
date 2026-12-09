"""Replay a run's event log with the policy the run itself used (Phase 6).

Our vLLM policies are ports of the simulator's, and from Phase 6 on the log
records arrivals (W), admissions (D) and releases (X) with the exact times the
policy used. So replaying a run with its own policy must give the same hits
for every admission. Prints IDENTICAL or DIFFERENT per run; exits 1 if any
differs.

    python sim/parity.py results/raw/phase6_df/*_log_*
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logtrace  # noqa: E402
import policies  # noqa: E402
from simulate import Simulator, run_blocks  # noqa: E402


def logged_policy(run_dir):
    """The policy line vLLM printed at start-up ("KV eviction policy: ..."), or None."""
    try:
        with open(os.path.join(run_dir, "server.log"), errors="replace") as f:
            for line in f:
                i = line.find("KV eviction policy: ")
                if i >= 0:
                    return line[i + len("KV eviction policy: "):].strip()
    except OSError:
        pass
    return None


def sim_name(config, logged=None):
    """Simulator policy name for a run's config (policy + env). For df, whether the
    inherit rule was on comes from the policy line vLLM logged when there is one: it is on by
    default since Phase 6.4b, and forks before that had no such rule (no "inherit=" printed)."""
    pol = str(config.get("policy", "lru"))
    env = {k: str(v) for k, v in (config.get("env") or {}).items()}
    if pol in ("lru", "lru_iface"):
        return "lru"
    if pol == "slru":
        return f"slru{round(float(env.get('KV_EVICT_SLRU_FRAC', '0.75') or 0.75) * 100)}"
    if pol == "s3fifo":
        t = int(env.get("KV_EVICT_S3FIFO_THRESHOLD", "1") or 1)
        return "s3fifo" if t == 1 else f"s3fifo{t}"
    if pol == "df":
        hl = float(env.get("KV_EVICT_HALF_LIFE", "30") or 30)
        q = env.get("KV_EVICT_QUEUE_PROTECT", "1").strip().lower() not in ("0", "false", "no", "off")
        if logged is not None:
            inherit = "inherit=1" in logged
        else:
            inherit = env.get("KV_EVICT_DF_INHERIT", "1").strip().lower() not in ("0", "false", "no", "off")
        base = "lfu" if math.isinf(hl) else f"df{hl:g}"
        return base + ("q" if q else "") + ("i" if inherit else "")
    raise ValueError(f"no simulator twin for policy {pol!r}")


def check(run_dir):
    with open(os.path.join(run_dir, "experiment.json")) as f:
        cfg = json.load(f)["config"]
    name = sim_name(cfg, logged_policy(run_dir))
    lives, actions, problems, times = logtrace.load(os.path.join(run_dir, "kv_events.tsv"), with_times=True)
    pol = policies.make(name, lives=lives, actions=actions)
    s = Simulator(run_blocks(run_dir), pol).run(lives, actions, times)
    same = s["hit_tokens"] == s["log_hit_tokens"] and s["lives_hit_differs"] == 0
    print(f"  {os.path.basename(os.path.normpath(run_dir))}: policy {cfg.get('policy')} -> sim {name}, "
          f"hit rate sim {s['token_hit_rate']} real {s['log_token_hit_rate']}, "
          f"lives {s['lives']}, differ {s['lives_hit_differs']}, trace problems {dict(problems)}"
          f"  ->  {'IDENTICAL' if same else 'DIFFERENT'}")
    return same


def main():
    ok = True
    for d in sys.argv[1:]:
        if os.path.exists(os.path.join(d, "kv_events.tsv")):
            ok &= check(d)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
