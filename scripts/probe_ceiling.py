"""Compare v3_full_s42 step waste AND compute exact physical throughput ceiling per map."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
from policy_lib import greedy

maps = json.loads((ROOT / "public-maps.json").read_text())
with np.load(ROOT / "runs/v3_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

for spec in maps:
    env = FastOvercookedEnv(spec)
    obs = env.reset(np.random.default_rng(2000), swap_starts=False)
    geo = kc.get_map_geo(np.asarray(obs["walls"], np.uint8), np.asarray(obs["objects"], np.uint8))
    rngs = [np.random.default_rng(3000 + r) for r in (0, 1)]
    tr = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
    hs = [actor.init_hidden(1), actor.init_hidden(1)]

    soups = 0
    pot_c = 0
    pot_e = 0
    pot_p = 0
    pot_r = 0
    stay_s = [0, 0]
    turn_s = [0, 0]
    mv_s = [0, 0]
    in_s = [0, 0]
    for t in range(400):
        for px, py in geo.pots:
            st = int(obs["pot_timers"][py, px])
            if st == 23: pot_e += 1
            elif st > 20: pot_p += 1
            elif st > 0: pot_c += 1
            else: pot_r += 1
        pp = [tuple(obs["players"][r]["position"]) for r in (0, 1)]
        pd = [int(obs["players"][r]["direction"]) for r in (0, 1)]
        acts = [4, 4]
        for r in (0, 1):
            f, v, tg, g, pot = kc.extract_state_and_targets(obs, r, tr[r])
            ma, hs[r] = actor.act_greedy_or_sample(f[None, :], v[None, :], hs[r], temperature=0.0, rngs=[rngs[r]])
            acts[r] = kc.execute_macro_action(ma[0], obs, r, tg, g, pot, tr[r], rngs[r])
        obs, rs, _, _ = env.step(acts[0], acts[1])
        soups += int(rs)
        for r in (0, 1):
            np_p, np_d = tuple(obs["players"][r]["position"]), int(obs["players"][r]["direction"])
            if acts[r] == 5: in_s[r] += 1
            elif acts[r] == 4: stay_s[r] += 1
            elif np_p != pp[r]: mv_s[r] += 1
            elif np_d != pd[r]: turn_s[r] += 1

    # Compute physical lower-bound agent-steps per soup (without bridges)
    best_loop = 999
    for k, p in enumerate(geo.pots):
        us = [u for u, _ in geo.adj[p]]
        dO = min(int(geo.d_O[u]) for u in us)
        dB = min(int(geo.d_B[u]) for u in us)
        dX = min(int(geo.d_X[u]) for u in us)
        if dO < 900 and dB < 900 and dX < 900:
            # 3 onions roundtrip (2*dO+2 each) + plate-pot-X (dB+dX+3) + return
            loop = 3 * (2 * dO + 2) + (dB + dX + 4) + min(dO, dB)
            best_loop = min(best_loop, loop)
    phys_ub = (800.0 / best_loop) if best_loop < 900 else -1.0
    tot_p = 400 * len(geo.pots)
    print(f"{spec['id']:17s} | v3_self={soups:2d} | noBridge_UB={phys_ub:5.1f} | "
          f"pots(E/P/C/R)={100*pot_e/tot_p:4.1f}/{100*pot_p/tot_p:4.1f}/{100*pot_c/tot_p:4.1f}/{100*pot_r/tot_p:4.1f} | "
          f"R0(mv/tn/st/in)={mv_s[0]:3d}/{turn_s[0]:3d}/{stay_s[0]:3d}/{in_s[0]:3d} | "
          f"R1(mv/tn/st/in)={mv_s[1]:3d}/{turn_s[1]:3d}/{stay_s[1]:3d}/{in_s[1]:3d}")
