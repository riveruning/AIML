"""Check why known-bottleneck self-play got 4.1 on seeds 2000..2007."""
import json, sys
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4_ROOT / "src"))
sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor

MACRO_NAMES = [
    "PICK_O_PILE", "PICK_O_CNT", "PICK_B_PILE", "PICK_B_CNT", "PICK_S_CNT",
    "PUT_POT_A", "PUT_POT_B", "DROP_HO_P", "DROP_CLR", "SCOOP_A", "SCOOP_B",
    "DROP_HO_B", "DELIVER", "DROP_HO_S", "STAGE_POT", "YIELD"
]

maps = {m["id"]: m for m in json.loads((LAB4_ROOT / "public-maps.json").read_text())}
with np.load(LAB4_ROOT / "runs/full_s42/latest_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

spec = maps["known-bottleneck"]
for i in range(8):
    env = FastOvercookedEnv(spec)
    obs = env.reset(np.random.default_rng(2000 + i), swap_starts=False)
    rngs = [np.random.default_rng(2000 + 1000 + 2 * i + r) for r in (0, 1)]
    tr = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
    hs = [actor.init_hidden(1), actor.init_hidden(1)]
    soups = 0
    log = []
    for t in range(400):
        acts = [4, 4]
        mas = [0, 0]
        for r in (0, 1):
            f, v, tg, geo, pot = kc.extract_state_and_targets(obs, r, tr[r])
            ma, hs[r] = actor.act_greedy_or_sample(f[None, :], v[None, :], hs[r], temperature=0.0, rngs=[rngs[r]])
            mas[r] = ma[0]
            acts[r] = kc.execute_macro_action(ma[0], obs, r, tg, geo, pot, tr[r], rngs[r])
        obs, rew, _, _ = env.step(acts[0], acts[1])
        soups += int(rew)
        if t in (40, 80, 150, 220, 300, 380):
            p0, i0 = tuple(obs["players"][0]["position"]), obs["players"][0]["inventory"]
            p1, i1 = tuple(obs["players"][1]["position"]), obs["players"][1]["inventory"]
            log.append(f"t={t}:p0={p0}(i{i0},{MACRO_NAMES[mas[0]]},a{acts[0]},s{tr[0].my_stuck},o{tr[0].osc_count}) p1={p1}(i{i1},{MACRO_NAMES[mas[1]]},a{acts[1]},s{tr[1].my_stuck},o{tr[1].osc_count})")
    print(f"seed {2000+i}: soups={soups}")
    if soups <= 5:
        for l in log:
            print("  ", l)
