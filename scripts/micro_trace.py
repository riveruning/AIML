"""Micro-trace exact step waste on known-ring(greedy), known-open(self), asymm_advantages(greedy), known-handoff(self)."""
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

maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
with np.load(ROOT / "runs/v2_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})


def trace(mid, mode, steps_show=(0, 60)):
    spec = maps[mid]
    env = FastOvercookedEnv(spec)
    obs = env.reset(np.random.default_rng(2000), swap_starts=False)
    rngs = [np.random.default_rng(3000 + r) for r in (0, 1)]
    tr = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
    hs = [actor.init_hidden(1), actor.init_hidden(1)]
    print(f"\n=== {mid} ({mode}) ===")
    tot = 0
    for t in range(400):
        acts = [4, 4]
        mas = [-1, -1]
        for r in (0, 1):
            if r == 1 and mode == "greedy":
                acts[r] = greedy(obs, r, rngs[r], "balanced")
            else:
                f, v, tg, geo, pot = kc.extract_state_and_targets(obs, r, tr[r])
                ma, hs[r] = actor.act_greedy_or_sample(f[None, :], v[None, :], hs[r], temperature=0.0, rngs=[rngs[r]])
                mas[r] = ma[0]
                acts[r] = kc.execute_macro_action(ma[0], obs, r, tg, geo, pot, tr[r], rngs[r])
        p0, i0 = tuple(obs["players"][0]["position"]), obs["players"][0]["inventory"]
        p1, i1 = tuple(obs["players"][1]["position"]), obs["players"][1]["inventory"]
        obs, rs, _, _ = env.step(acts[0], acts[1])
        tot += int(rs)
        if steps_show[0] <= t < steps_show[1]:
            m0 = MACROS[mas[0]]
            m1 = MACROS[mas[1]] if mas[1] >= 0 else "GRD"
            pots = [int(obs["pot_timers"][y, x]) for x, y in kc.get_map_geo(np.asarray(obs["walls"], np.uint8), np.asarray(obs["objects"], np.uint8)).pots]
            print(f"t={t:3d} p0={p0}(i{i0},{m0:5s},a{acts[0]},d{tr[0].detour_timer},o{tr[0].osc_count}) p1={p1}(i{i1},{m1:5s},a{acts[1]}) pots={pots}" + (" *SOUP*" if rs else ""))
    print(f"TOTAL SOUPS = {tot}")


trace("known-ring", "greedy", (0, 55))
trace("known-open", "self", (0, 55))
trace("asymm_advantages", "greedy", (0, 45))
trace("known-handoff", "self", (0, 50))
