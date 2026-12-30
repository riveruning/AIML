"""Evaluate one or more weight .npz checkpoints (or an ensemble) via fast parallel evaluator."""
import argparse
import sys
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4_ROOT / "src"))
sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from eval_parallel import eval_actor_parallel


def load_w(path):
    with np.load(path, allow_pickle=False) as w:
        return {k: np.asarray(w[k], dtype=np.float32) for k in w.files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+", help="Path(s) to .npz weights")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--label", default=None)
    ap.add_argument("--ensemble", action="store_true")
    ap.add_argument("--rl-partners", nargs="*", default=[])
    args = ap.parse_args()

    extra = {f"rl_{i}": load_w(p) for i, p in enumerate(args.rl_partners)} if args.rl_partners else None
    if args.ensemble:
        lbl = args.label or f"ens_{len(args.weights)}"
        eval_actor_parallel([load_w(wp) for wp in args.weights], episodes=args.episodes,
                            temp=args.temp, label=lbl, extra_rl_partners=extra)
    else:
        for wp in args.weights:
            lbl = args.label or Path(wp).parent.name + "_" + Path(wp).stem[:4]
            eval_actor_parallel(load_w(wp), episodes=args.episodes,
                                temp=args.temp, label=lbl, extra_rl_partners=extra)
