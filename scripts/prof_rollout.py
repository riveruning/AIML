"""Profile exact per-function timing of rl_rollout_planner on 1 episode."""
import cProfile, json, pstats, sys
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

m = [x for x in json.loads((ROOT / "public-maps.json").read_text()) if x["id"] == "known-multiroom"][0]
with np.load(ROOT / "runs/v2_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

env = FastOvercookedEnv(m)
obs = env.reset(np.random.default_rng(2000))
tr = kc.EpisodeTracker(0)
h = actor.init_hidden(1)
pl = rp.EpisodePlannerState(0, 0, actor)
gr = np.random.default_rng(3001)

pr = cProfile.Profile()
pr.enable()
soups = 0
for _ in range(400):
    f, v, tg, geo, pot = kc.extract_state_and_targets(obs, 0, tr)
    lg, h = actor.step(f[None, :], v[None, :], h)
    pl.update_partner_belief(obs, geo, actor)
    ma = rp.plan_macro_with_rollout(obs, 0, tr, h[0], pl, actor, lg[0], v, geo, horizon=24)
    a0 = kc.execute_macro_action(ma, obs, 0, tg, geo, pot, tr, None)
    a1 = greedy(obs, 1, gr, "balanced")
    obs, r, _, _ = env.step(a0, a1)
    soups += r
pr.disable()
print(f"soups={soups}")
pstats.Stats(pr).sort_stats("tottime").print_stats(18)
