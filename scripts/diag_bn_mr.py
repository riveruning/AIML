"""Diagnose exact per-pot & bridge utilization on our 4 highest-headroom maps!"""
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

maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
actors = []
for p in ("runs/v3_full_s42/best_weights.npz", "runs/v4_self_spec/best_weights.npz", "runs/v4_cross_spec/ckpt_u200.npz"):
    with np.load(ROOT / p, allow_pickle=False) as w:
        actors.append(NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files}))

for mid in ("counter_circuit", "known-ring", "known-bottleneck", "known-multiroom", "known-handoff"):
    m = maps[mid]
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(2000), random_spawn=False, swap_starts=False)
    geo = kc.get_map_geo(obs["walls"], obs["objects"])
    tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
    h0s = [a.init_hidden(1) for a in actors]
    h1s = [a.init_hidden(1) for a in actors]
    plan = []
    pidx = 0
    pot_scoops = [0] * len(geo.pots)
    pot_ready_w = [0] * len(geo.pots)
    pot_cook_s = [0] * len(geo.pots)
    br_drops = 0
    br_picks = 0
    tot = 0.0
    prev_br = {c: int(obs["objects"][c[1], c[0]]) for c in (geo.bridge_counters or geo.shared_counters)}
    for t in range(400):
        if pidx >= len(plan):
            plan = rp._plan_self_chunk(rp.MicroSim(obs, geo), geo, actors, tr0, tr1, h0s, h1s,
                                       chunk_len=36, lookahead=72, n_samples=24, full_mode=True, seed=60000 + t)
            pidx = 0
        a0, a1, *_ = plan[pidx]; pidx += 1
        f0, v0, _, _, _ = kc.extract_state_and_targets(obs, 0, tr0, geo=geo)
        f1, v1, _, _, _ = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
        for ai, act in enumerate(actors):
            _, hs = act.step(np.stack([f0, f1]), np.stack([v0, v1]), np.concatenate([h0s[ai], h1s[ai]]))
            h0s[ai], h1s[ai] = hs[0:1], hs[1:2]
        tr0.last_my_action = a0; tr1.last_my_action = a1
        pre_st = [int(obs["pot_timers"][y, x]) for x, y in geo.pots]
        obs, r, _, _ = env.step(a0, a1)
        tot += r
        post_st = [int(obs["pot_timers"][y, x]) for x, y in geo.pots]
        for k in range(len(geo.pots)):
            if pre_st[k] == 0:
                pot_ready_w[k] += 1
            elif pre_st[k] <= 20:
                pot_cook_s[k] += 1
            if pre_st[k] == 0 and post_st[k] == 23:
                pot_scoops[k] += 1
        for c in prev_br:
            o = int(obs["objects"][c[1], c[0]])
            if prev_br[c] == 2 and o in (3, 5, 9):
                br_drops += 1
            elif prev_br[c] in (3, 5, 9) and o == 2:
                br_picks += 1
            prev_br[c] = o
    print(f"{mid:18s} | soups={tot:4.1f} | pot_scoops={pot_scoops} | cook_steps={pot_cook_s} | ready_w={pot_ready_w} | br_drop/pick={br_drops}/{br_picks}", flush=True)
