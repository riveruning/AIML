"""Inspect WHY R1 walked 304 steps for 38 interacts on known-ring and 340 steps on known-bottleneck!"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor

MACROS = [
    "PK_O", "PK_Oc", "PK_B", "PK_Bc", "PK_Sc",
    "PUT_A", "PUT_B", "HO_O", "CLR", "SCP_A", "SCP_B",
    "HO_B", "DEL", "HO_S", "STG", "YLD"
]

maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
with np.load(ROOT / "runs/v3_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

for mid in ("known-ring", "known-bottleneck", "known-open"):
    spec = maps[mid]
    env = FastOvercookedEnv(spec)
    obs = env.reset(np.random.default_rng(2000), swap_starts=False)
    rngs = [np.random.default_rng(3000 + r) for r in (0, 1)]
    tr = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
    hs = [actor.init_hidden(1), actor.init_hidden(1)]
    print(f"\n=== {mid} (v3_full_s42) ===")
    for t in range(120):
        acts = [4, 4]
        mas = [0, 0]
        tgs = [None, None]
        for r in (0, 1):
            f, v, tg, geo, pot = kc.extract_state_and_targets(obs, r, tr[r])
            ma, hs[r] = actor.act_greedy_or_sample(f[None, :], v[None, :], hs[r], temperature=0.0, rngs=[rngs[r]])
            mas[r] = ma[0]
            tgs[r] = tg.get(ma[0], (None, False))[0]
            acts[r] = kc.execute_macro_action(ma[0], obs, r, tg, geo, pot, tr[r], rngs[r])
        p0, i0 = tuple(obs["players"][0]["position"]), obs["players"][0]["inventory"]
        p1, i1 = tuple(obs["players"][1]["position"]), obs["players"][1]["inventory"]
        obs, rs, _, _ = env.step(acts[0], acts[1])
        if t < 45 or rs:
            pots = [int(obs["pot_timers"][y, x]) for x, y in geo.pots]
            print(f"t={t:3d} p0={p0}(i{i0},{MACROS[mas[0]]:5s}->{tgs[0]},a{acts[0]},d{tr[0].detour_timer}) "
                  f"p1={p1}(i{i1},{MACROS[mas[1]]:5s}->{tgs[1]},a{acts[1]},d{tr[1].detour_timer}) pots={pots}" + (" *SOUP*" if rs else ""))
