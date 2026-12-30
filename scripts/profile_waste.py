"""Deep pot-utilization & step-budget profiler for all 10 known maps (self + greedy)."""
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

MACROS = [
    "PK_O", "PK_Oc", "PK_B", "PK_Bc", "PK_Sc",
    "PUT_A", "PUT_B", "HO_O", "CLR", "SCP_A", "SCP_B",
    "HO_B", "DEL", "HO_S", "STG", "YLD"
]

maps = json.loads((ROOT / "public-maps.json").read_text())
with np.load(ROOT / "runs/v2_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})


def profile_map(spec, mode="self"):
    env = FastOvercookedEnv(spec)
    obs = env.reset(np.random.default_rng(2000), swap_starts=False)
    rngs = [np.random.default_rng(3000 + r) for r in (0, 1)]
    tr = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
    hs = [actor.init_hidden(1), actor.init_hidden(1)]

    soups = 0
    pot_empty = 0
    pot_part = 0
    pot_cook = 0
    pot_ready = 0
    inv_steps = [{1: 0, 3: 0, 5: 0, 9: 0}, {1: 0, 3: 0, 5: 0, 9: 0}]
    stay_steps = [0, 0]
    turn_steps = [0, 0]
    collide_steps = [0, 0]
    move_steps = [0, 0]
    int_steps = [0, 0]
    macro_hist = [{}, {}]
    geo0 = kc.get_map_geo(np.asarray(obs["walls"], dtype=np.uint8), np.asarray(obs["objects"], dtype=np.uint8))
    pots = geo0.pots
    n_pots = len(pots)

    for t in range(400):
        # Pot states
        for x, y in pots:
            st = int(obs["pot_timers"][y, x])
            if st == 23: pot_empty += 1
            elif st > 20: pot_part += 1
            elif st > 0: pot_cook += 1
            else: pot_ready += 1

        prev_pos = [tuple(obs["players"][r]["position"]) for r in (0, 1)]
        prev_dir = [int(obs["players"][r]["direction"]) for r in (0, 1)]
        for r in (0, 1):
            inv_steps[r][int(obs["players"][r]["inventory"])] += 1

        acts = [4, 4]
        for r in (0, 1):
            if r == 1 and mode == "greedy":
                acts[r] = greedy(obs, r, rngs[r], "balanced")
            else:
                f, v, tg, geo, pot = kc.extract_state_and_targets(obs, r, tr[r])
                ma, hs[r] = actor.act_greedy_or_sample(f[None, :], v[None, :], hs[r], temperature=0.0, rngs=[rngs[r]])
                mname = MACROS[ma[0]]
                macro_hist[r][mname] = macro_hist[r].get(mname, 0) + 1
                acts[r] = kc.execute_macro_action(ma[0], obs, r, tg, geo, pot, tr[r], rngs[r])

        obs, r_s, _, _ = env.step(acts[0], acts[1])
        soups += int(r_s)
        for r in (0, 1):
            np_pos = tuple(obs["players"][r]["position"])
            np_dir = int(obs["players"][r]["direction"])
            if acts[r] == 5:
                int_steps[r] += 1
            elif acts[r] == 4:
                stay_steps[r] += 1
            elif np_pos != prev_pos[r]:
                move_steps[r] += 1
            elif np_dir != prev_dir[r]:
                turn_steps[r] += 1
            else:
                collide_steps[r] += 1

    tot_p = 400 * n_pots
    print(f"{spec['id']:17s} ({mode:6s}) | soups={soups:2d} | pots(E/P/C/R)%={100*pot_empty/tot_p:4.1f}/{100*pot_part/tot_p:4.1f}/{100*pot_cook/tot_p:4.1f}/{100*pot_ready/tot_p:4.1f} | "
          f"R0(mv/tn/st/cl/in)={move_steps[0]}/{turn_steps[0]}/{stay_steps[0]}/{collide_steps[0]}/{int_steps[0]} | "
          f"R0_inv(E/O/B/S)={inv_steps[0][1]}/{inv_steps[0][3]}/{inv_steps[0][5]}/{inv_steps[0][9]}")
    if mode == "self":
        top0 = sorted(macro_hist[0].items(), key=lambda x: -x[1])[:5]
        top1 = sorted(macro_hist[1].items(), key=lambda x: -x[1])[:5]
        print(f"    R0 top: {top0} | R1 top: {top1}")


for m in maps:
    profile_map(m, "self")
print("--- CROSS WITH GREEDY ---")
for m in maps:
    profile_map(m, "greedy")
