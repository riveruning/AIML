"""Test pure (SUPPLIER, COOKER) and (DELIVERER, LOADER) ceilings across all 10 known maps!"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
import rl_rollout_planner as rp

maps = json.loads((ROOT / "public-maps.json").read_text())
with np.load(ROOT / "runs/v3_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

configs = [
    ("RL,RL", rp.CAND_PURE_RL, rp.CAND_PURE_RL),
    ("SUP,COOK", rp.CAND_CHAIN_SUPPLIER, rp.CAND_CHAIN_COOKER),
    ("COOK,SUP", rp.CAND_CHAIN_COOKER, rp.CAND_CHAIN_SUPPLIER),
    ("DEL,LOAD", rp.CAND_CHAIN_DELIVERER, rp.CAND_CHAIN_LOADER),
    ("LOAD,DEL", rp.CAND_CHAIN_LOADER, rp.CAND_CHAIN_DELIVERER),
]

for m in maps:
    row = []
    for name, c0, c1 in configs:
        env = FastOvercookedEnv(m)
        obs = env.reset(np.random.default_rng(1000), swap_starts=False)
        tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
        h0, h1 = actor.init_hidden(1), actor.init_hidden(1)
        sp = 0.0
        for _ in range(400):
            f0, v0, tg0, geo, pot0 = kc.extract_state_and_targets(obs, 0, tr0)
            f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
            lg0, h0 = actor.step(f0[None, :], v0[None, :], h0)
            lg1, h1 = actor.step(f1[None, :], v1[None, :], h1)
            ma0 = rp._resolve_cand(c0, obs, 0, v0, int(np.argmax(lg0[0])), geo)
            ma1 = rp._resolve_cand(c1, obs, 1, v1, int(np.argmax(lg1[0])), geo)
            a0 = kc.execute_macro_action(ma0, obs, 0, tg0, geo, pot0, tr0, None)
            a1 = kc.execute_macro_action(ma1, obs, 1, tg1, geo, pot1, tr1, None)
            obs, r, _, _ = env.step(a0, a1)
            sp += r
        row.append(f"{name}={sp:4.1f}")
    print(f"{m['id']:18s} (br={len(geo.bridge_counters):2d} sh={len(geo.shared_counters):2d}): " + " | ".join(row), flush=True)
