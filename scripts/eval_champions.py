"""Fast champion & ensemble sweep across 3 greedy styles + 2 strictly unseen RL partners."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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
    with np.load(LAB4_ROOT / rel, allow_pickle=False) as w:
        return {k: np.asarray(w[k], dtype=np.float32) for k in w.files}


if __name__ == "__main__":
    w_s42 = load_w("runs/v2_full_s42/best_weights.npz")
    w_s123 = load_w("runs/v2_full_s123/best_weights.npz")
    w_s456 = load_w("runs/v2_full_s456/best_weights.npz")
    w_s2 = load_w("runs/v2_s2_s42/best_weights.npz")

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
        ("ens_s42_s123_s2", [w_s42, w_s123, w_s2]),
        ("ens_4full", [w_s42, w_s123, w_s456, w_s2]),
    ]

    summary = {}
    with mp.get_context("spawn").Pool(processes=10) as pool:
        print("=== A. 3 Greedy Partners (8 eps/cond) ===", flush=True)
        for name, w in candidates:
            res = eval_actor_parallel(w, episodes=8, pool=pool, label=name)
            summary[name + "_greedy"] = {k: round(float(v), 4) for k, v in res.items() if isinstance(v, (int, float))}

        print("\n=== B. 3 Greedy + 2 Strictly Unseen RL Partners (8 eps/cond) ===", flush=True)
        for name, w in [
            ("s42_best", w_s42),
            ("s2_best", w_s2),
            ("ens_3seeds", [w_s42, w_s123, w_s456]),
            ("ens_s42_s123_s2", [w_s42, w_s123, w_s2]),
            ("ens_4full", [w_s42, w_s123, w_s456, w_s2]),
        ]:
            res = eval_actor_parallel(w, episodes=8, extra_rl_partners=unseen_rl, pool=pool, label=name + "+RL")
            summary[name + "_withRL"] = {k: round(float(v), 4) for k, v in res.items() if isinstance(v, (int, float))}

        print("\n=== C. 2x2 Ablations (8 eps/cond, greedy + unseen RL) ===", flush=True)
        for aname, rel in [
            ("v2_base_s42", "runs/v2_base_s42/best_weights.npz"),
            ("v2_impa_s42", "runs/v2_impa_s42/best_weights.npz"),
            ("v2_impb_s42", "runs/v2_impb_s42/best_weights.npz"),
        ]:
            if (LAB4_ROOT / rel).exists():
                wa = load_w(rel)
                rg = eval_actor_parallel(wa, episodes=8, pool=pool, label=aname + "_g")
                rr = eval_actor_parallel(wa, episodes=8, extra_rl_partners=unseen_rl, pool=pool, label=aname + "+RL")
                summary[aname + "_greedy"] = {k: round(float(v), 4) for k, v in rg.items() if isinstance(v, (int, float))}
                summary[aname + "_withRL"] = {k: round(float(v), 4) for k, v in rr.items() if isinstance(v, (int, float))}

    out_p = LAB4_ROOT / "runs" / "champion_sweep.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
