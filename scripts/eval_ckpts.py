import sys, numpy as np
from pathlib import Path
LAB4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4 / "src"))
sys.path.insert(0, str(LAB4 / "scripts"))
from eval_parallel import eval_actor_parallel


def main():
    # Also load baseline_s101 as an UNSEEN RL PARTNER when evaluating full_s42!
    with np.load(LAB4 / "runs/baseline_s101/best_weights.npz", allow_pickle=False) as d:
        w_base = {k: d[k] for k in d.files}
    with np.load(LAB4 / "runs/full_s42/best_weights.npz", allow_pickle=False) as d:
        w_fbest = {k: d[k] for k in d.files}
    with np.load(LAB4 / "runs/full_s42/latest_weights.npz", allow_pickle=False) as d:
        w_flat = {k: d[k] for k in d.files}

    print("=== Eval WITH NEW ANTI-OSCILLATION NAVIGATOR (3 greedy partners) ===")
    eval_actor_parallel(w_base, episodes=8, temp=0.0, label="base_s101_best")
    eval_actor_parallel(w_fbest, episodes=8, temp=0.0, label="full_s42_best")
    eval_actor_parallel(w_flat, episodes=8, temp=0.0, label="full_s42_latest")

    print("\n=== Eval WITH UNSEEN RL PARTNER (3 greedy + unseen RL bot!) ===")
    eval_actor_parallel(w_fbest, episodes=8, extra_rl_partners={"rl_unseen": w_base}, temp=0.0, label="full_best+RLp")
    eval_actor_parallel(w_flat, episodes=8, extra_rl_partners={"rl_unseen": w_base}, temp=0.0, label="full_lat+RLp")


if __name__ == "__main__":
    main()
