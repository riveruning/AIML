"""Comprehensive benchmark comparing single checkpoints, log-prob ensembles, and 2x2 ablations
with BOTH official greedy partners (3 styles) AND 2 strictly held-out unseen RL partners."""
import json
import multiprocessing as mp
import sys
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4_ROOT / "src"))
sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from eval_parallel import eval_actor_parallel


def load_w(rel):
    p = LAB4_ROOT / rel
    with np.load(p, allow_pickle=False) as w:
        return {k: np.asarray(w[k], dtype=np.float32) for k in w.files}


if __name__ == "__main__":
    w_s42 = load_w("runs/v2_full_s42/best_weights.npz")
    w_s123 = load_w("runs/v2_full_s123/best_weights.npz")
    w_s456 = load_w("runs/v2_full_s456/best_weights.npz")
    w_s456_lat = load_w("runs/v2_full_s456/latest_weights.npz")
    w_s2 = load_w("runs/v2_s2_s42/best_weights.npz")
    w_s2_lat = load_w("runs/v2_s2_s42/latest_weights.npz")

    # Strictly unseen RL partners (never included in any FCP pool!)
    unseen_rl = {
        "unseen_v1_base": load_w("runs/baseline_s101/best_weights.npz"),
        "unseen_v2_base": load_w("runs/v2_base_s42/best_weights.npz"),
    }

    candidates = [
        ("s42_best", w_s42),
        ("s123_best", w_s123),
        ("s456_best", w_s456),
        ("s2_best", w_s2),
        ("ens_3seeds", [w_s42, w_s123, w_s456]),
        ("ens_3seeds_lat", [w_s42, w_s123, w_s456_lat]),
        ("ens_4models", [w_s42, w_s123, w_s456, w_s2]),
        ("ens_s42_s123_s2", [w_s42, w_s123, w_s2]),
        ("ens_s42_s2", [w_s42, w_s2]),
    ]

    summary = {}
    with mp.get_context("spawn").Pool(processes=12) as pool:
        print("=== PART 1: 3 Greedy Partners (12 eps/cond) ===", flush=True)
        for name, w in candidates:
            res = eval_actor_parallel(w, episodes=12, pool=pool, label=name)
            summary[name + "_greedy"] = {k: round(float(v), 4) for k, v in res.items() if isinstance(v, (int, float))}

        print("\n=== PART 2: 3 Greedy + 2 Strictly Unseen RL Partners (10 eps/cond) ===", flush=True)
        for name, w in [
            ("s42_best", w_s42),
            ("s123_best", w_s123),
            ("s2_best", w_s2),
            ("ens_3seeds", [w_s42, w_s123, w_s456]),
            ("ens_4models", [w_s42, w_s123, w_s456, w_s2]),
            ("ens_s42_s123_s2", [w_s42, w_s123, w_s2]),
        ]:
            res = eval_actor_parallel(w, episodes=10, extra_rl_partners=unseen_rl, pool=pool, label=name + "+RL")
            summary[name + "_withRL"] = {k: round(float(v), 4) for k, v in res.items() if isinstance(v, (int, float))}

        # Also evaluate 2x2 ablation suite if finished
        print("\n=== PART 3: 2x2 Ablation Suite (12 eps/cond, greedy + 2 unseen RL) ===", flush=True)
        for aname, rel in [
            ("v2_base_s42", "runs/v2_base_s42/best_weights.npz"),
            ("v2_impa_s42", "runs/v2_impa_s42/best_weights.npz"),
            ("v2_impb_s42", "runs/v2_impb_s42/best_weights.npz"),
        ]:
            if (LAB4_ROOT / rel).exists():
                wa = load_w(rel)
                res_g = eval_actor_parallel(wa, episodes=12, pool=pool, label=aname + "_g")
                res_r = eval_actor_parallel(wa, episodes=10, extra_rl_partners=unseen_rl, pool=pool, label=aname + "+RL")
                summary[aname + "_greedy"] = {k: round(float(v), 4) for k, v in res_g.items() if isinstance(v, (int, float))}
                summary[aname + "_withRL"] = {k: round(float(v), 4) for k, v in res_r.items() if isinstance(v, (int, float))}

    out_p = LAB4_ROOT / "runs" / "ensemble_ablation_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full summary to {out_p}", flush=True)
