"""Diagnose why asymm_advantages Role 0 with greedy scores 15-16 instead of 22+ even with H=26 Rollout!"""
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

for my_role in (0, 1):
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(3000), swap_starts=False)
    tr = kc.EpisodeTracker(my_role)
    h = actor.init_hidden(1)
    ctrl = rp.DualEpisodeController(my_role, 0, actor, actor, use_rollout=True, horizon=26, prior_weight=0.30)
    gr = np.random.default_rng(4000)
    tot = 0
    invs = {1: 0, 3: 0, 5: 0, 9: 0}
    for t in range(400):
        f, v, tg, geo, pot = kc.extract_state_and_targets(obs, my_role, tr)
        lg, h = actor.step(f[None, :], v[None, :], h)
        ma = ctrl.choose_macro(obs, geo, tr, actor, actor, lg[0], h[0], lg[0], h[0], v)
        a_me = kc.execute_macro_action(ma, obs, my_role, tg, geo, pot, tr, None)
        a_ot = greedy(obs, 1 - my_role, gr, "balanced")
        a0, a1 = (a_me, a_ot) if my_role == 0 else (a_ot, a_me)
        invs[int(obs["players"][my_role]["inventory"])] += 1
        obs, r, _, _ = env.step(a0, a1)
        tot += r
        if t in (15, 30, 60, 120, 200):
            print(f"  role={my_role} t={t:3d} self_m={ctrl.is_self_mode} gr_p={ctrl.partner_is_greedy} "
                  f"(gr={ctrl.gr_match_ema:.2f} cr={ctrl.cr_match_ema:.2f}) my_inv={obs['players'][my_role]['inventory']} "
                  f"ot_inv={obs['players'][1-my_role]['inventory']} tot={tot}")
    print(f"=== asymm_advantages my_role={my_role} | soups={tot} | inv_steps={invs} ===")
