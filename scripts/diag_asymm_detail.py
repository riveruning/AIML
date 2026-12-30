"""Inspect exact candidate scores on asymm_advantages Role 0 vs greedy."""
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
import rl_rollout_planner as rp

m = [x for x in json.loads((ROOT / "public-maps.json").read_text()) if x["id"] == "asymm_advantages"][0]
with np.load(ROOT / "runs/v3_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

env = FastOvercookedEnv(m)
obs = env.reset(np.random.default_rng(3000), swap_starts=False)
geo = kc.get_map_geo(obs["walls"], obs["objects"])
u0 = geo.cell_to_id[tuple(obs["players"][0]["position"])]
u1 = geo.cell_to_id[tuple(obs["players"][1]["position"])]
print("comp0:", geo.comp[u0], "comp1:", geo.comp[u1])
print("room_OP:", geo.room_OP, "room_BPX:", geo.room_BPX)

# Test what pure CAND_SCOOP_HOLD_CHAIN gets on Role 0 vs greedy!
for forced in (False, True):
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(3000), swap_starts=False)
    tr = kc.EpisodeTracker(0)
    h = actor.init_hidden(1)
    gr = np.random.default_rng(4000)
    tot = 0
    for t in range(400):
        f, v, tg, geo, pot = kc.extract_state_and_targets(obs, 0, tr)
        lg, h = actor.step(f[None, :], v[None, :], h)
        rma = int(np.argmax(lg[0]))
        if forced:
            ma = rp._resolve_cand(rp.CAND_SCOOP_HOLD_CHAIN, int(obs["players"][0]["inventory"]), v, rma)
        else:
            ma = rma
        a0 = kc.execute_macro_action(ma, obs, 0, tg, geo, pot, tr, None)
        a1 = greedy(obs, 1, gr, "balanced")
        obs, r, _, _ = env.step(a0, a1)
        tot += r
    print(f"Role 0 forced_scoop_hold={forced}: soups={tot}")
