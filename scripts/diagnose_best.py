import json, sys, numpy as np
from pathlib import Path

LAB4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4 / "src"))
sys.path.insert(0, str(LAB4 / "scripts"))

from eval_parallel import eval_actor_parallel, load_known_maps
from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor


def main():
    for ckpt_path in ["runs/full_s42/best_weights.npz", "runs/full_s42/latest_weights.npz"]:
        p = LAB4 / ckpt_path
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as d:
            w = {k: d[k] for k in d.files}
        print(f"\n=== Testing temperatures on {ckpt_path} ===", flush=True)
        for temp in [0.0, 0.25, 0.5, 0.75, 1.0]:
            eval_actor_parallel(w, episodes=6, temp=temp, label=f"T={temp}")

    p = LAB4 / "runs/full_s42/latest_weights.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as d:
            w = {k: d[k] for k in d.files}
        maps = {m["id"]: m for m in load_known_maps()}
        for mid in ["known-bottleneck", "cramped_room", "counter_circuit"]:
            print(f"\n--- Trace {mid} self-play (T=0.0) ---", flush=True)
            env = FastOvercookedEnv(maps[mid])
            obs = env.reset(np.random.default_rng(2000), random_spawn=(maps[mid]["source"] == "generated"))
            act = NumpyRecurrentActor(w)
            h = [act.init_hidden(1), act.init_hidden(1)]
            tr = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
            rng = [np.random.default_rng(10), np.random.default_rng(11)]
            tot = 0.0
            for t in range(400):
                pa = []
                mas = []
                for r in (0, 1):
                    f, v, tg, geo, pot = kc.extract_state_and_targets(obs, r, tr[r])
                    lg, h[r] = act.step(f[None, :], v[None, :], h[r])
                    ma = int(np.argmax(lg[0]))
                    mas.append(ma)
                    pa.append(kc.execute_macro_action(ma, obs, r, tg, geo, pot, tr[r], rng[r]))
                if t < 15 or (100 <= t < 115) or (250 <= t < 260):
                    pl = obs["players"]
                    pots = [(pp, int(obs["pot_timers"][pp[1], pp[0]])) for pp in env.pots]
                    print(f"  t={t:3d} p0=({pl[0]['position']},i={pl[0]['inventory']},ma={mas[0]},a={pa[0]}) p1=({pl[1]['position']},i={pl[1]['inventory']},ma={mas[1]},a={pa[1]}) pots={pots} tot={tot}")
                obs, rew, _, _ = env.step(pa[0], pa[1])
                tot += rew
            print(f"  FINAL soups on {mid}: {tot}", flush=True)


if __name__ == "__main__":
    main()
