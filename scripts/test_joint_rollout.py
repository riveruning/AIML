"""Verify 0-mismatch twin determinism & self-play gains of Joint Multi-Agent Rollout."""
import json, sys, time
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

tot_pure = []
tot_joint = []
max_t16 = 0.0
for m in maps:
    # 1. Pure RL self-play
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(1000), swap_starts=False)
    tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
    h0, h1 = actor.init_hidden(1), actor.init_hidden(1)
    sp_pure = 0.0
    for _ in range(400):
        f0, v0, tg0, geo, pot0 = kc.extract_state_and_targets(obs, 0, tr0)
        f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
        lg0, h0 = actor.step(f0[None, :], v0[None, :], h0)
        lg1, h1 = actor.step(f1[None, :], v1[None, :], h1)
        a0 = kc.execute_macro_action(int(np.argmax(lg0[0])), obs, 0, tg0, geo, pot0, tr0, None)
        a1 = kc.execute_macro_action(int(np.argmax(lg1[0])), obs, 1, tg1, geo, pot1, tr1, None)
        obs, r, _, _ = env.step(a0, a1)
        sp_pure += r

    # 2. Symmetric Joint Multi-Agent Rollout self-play
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(1000), swap_starts=False)
    tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
    h0, h1 = actor.init_hidden(1), actor.init_hidden(1)
    c0 = rp.DualEpisodeController(0, 0, actor, actor, use_rollout=True, self_rollout=True, self_horizon=24)
    c1 = rp.DualEpisodeController(1, 0, actor, actor, use_rollout=True, self_rollout=True, self_horizon=24)
    sp_j = 0.0
    t0 = time.perf_counter()
    for _ in range(400):
        f0, v0, tg0, geo, pot0 = kc.extract_state_and_targets(obs, 0, tr0)
        f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
        lg0, h0 = actor.step(f0[None, :], v0[None, :], h0)
        lg1, h1 = actor.step(f1[None, :], v1[None, :], h1)
        ma0 = c0.choose_macro(obs, geo, tr0, actor, actor, lg0[0], h0[0], lg0[0], h0[0], v0)
        ma1 = c1.choose_macro(obs, geo, tr1, actor, actor, lg1[0], h1[0], lg1[0], h1[0], v1)
        a0 = kc.execute_macro_action(ma0, obs, 0, tg0, geo, pot0, tr0, None)
        a1 = kc.execute_macro_action(ma1, obs, 1, tg1, geo, pot1, tr1, None)
        obs, r, _, _ = env.step(a0, a1)
        sp_j += r
    dt = time.perf_counter() - t0
    est16 = dt * 16.0  # Note: both agents ran here, so single-agent est16 is dt*8, total 2-agent self-play is dt*16!
    max_t16 = max(max_t16, est16)
    tot_pure.append(sp_pure)
    tot_joint.append(sp_j)
    print(f"  {m['id']:20s}: pure={sp_pure:5.1f} -> joint={sp_j:5.1f} ({sp_j-sp_pure:+5.1f}) | mism=({c0.self_mismatches},{c1.self_mismatches}) | 1ep={dt:.2f}s est16={est16:.1f}s")

print(f"\nSELF-PLAY MEAN: pure={np.mean(tot_pure):.3f} -> joint={np.mean(tot_joint):.3f} ({np.mean(tot_joint)-np.mean(tot_pure):+.3f}) | max_est16={max_t16:.1f}s")
