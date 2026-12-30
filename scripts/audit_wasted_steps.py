"""Micro-efficiency audit: measure EVERY wasted step in kitchen_core across all 10 maps!"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor

maps = json.loads((ROOT / "public-maps.json").read_text())
with np.load(ROOT / "runs/v3_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

print(f"{'Map':18s} | {'Soup':4s} | {'Move':4s} | {'Turn':4s} | {'Stay':4s} | {'Blk':4s} | {'Int':4s} | {'PlCmp':5s} | {'PotIdle':7s} | {'ReadyW':6s}")
print("-" * 92)
for m in maps:
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(1000), swap_starts=False)
    tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
    h0, h1 = actor.init_hidden(1), actor.init_hidden(1)
    geo = kc.get_map_geo(obs["walls"], obs["objects"])
    moves = turns = stays = blocked = interacts = pl_camp = pot_idle = ready_wait = 0
    soups = 0.0
    for t in range(400):
        p0_pre = tuple(obs["players"][0]["position"])
        p1_pre = tuple(obs["players"][1]["position"])
        d0_pre = int(obs["players"][0]["direction"])
        d1_pre = int(obs["players"][1]["direction"])
        i0_pre = int(obs["players"][0]["inventory"])
        i1_pre = int(obs["players"][1]["inventory"])

        timers = obs["pot_timers"]
        sts = [int(timers[y, x]) for x, y in geo.pots]
        for st in sts:
            if st > 20:
                pot_idle += 1
            elif st == 0:
                ready_wait += 1
        min_ac = min((st for st in sts if st <= 20), default=99)
        for iv in (i0_pre, i1_pre):
            if iv == 5 and min_ac > 5:
                pl_camp += 1

        f0, v0, tg0, _, pot0 = kc.extract_state_and_targets(obs, 0, tr0, geo=geo)
        f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
        lg0, h0 = actor.step(f0[None, :], v0[None, :], h0)
        lg1, h1 = actor.step(f1[None, :], v1[None, :], h1)
        a0 = kc.execute_macro_action(int(np.argmax(lg0[0])), obs, 0, tg0, geo, pot0, tr0, None)
        a1 = kc.execute_macro_action(int(np.argmax(lg1[0])), obs, 1, tg1, geo, pot1, tr1, None)
        obs, r, _, _ = env.step(a0, a1)
        soups += r

        for j, a, pp, dp in ((0, a0, p0_pre, d0_pre), (1, a1, p1_pre, d1_pre)):
            pn = tuple(obs["players"][j]["position"])
            dn = int(obs["players"][j]["direction"])
            if a == 5:
                interacts += 1
            elif a == 4:
                stays += 1
            else:
                if pn != pp:
                    moves += 1
                elif dn != dp:
                    turns += 1
                else:
                    blocked += 1

    print(f"{m['id']:18s} | {soups:4.1f} | {moves:4d} | {turns:4d} | {stays:4d} | {blocked:4d} | {interacts:4d} | {pl_camp:5d} | {pot_idle:7d} | {ready_wait:6d}")
