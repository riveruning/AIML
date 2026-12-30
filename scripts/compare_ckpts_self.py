"""Compare v2_full_s42, v3_full_s42, v4_self_spec, v4_cross_spec on all 10 maps (both swap=False & True) + ReadyW."""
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
ckpts = [
    ("v2_full_s42", "runs/v2_full_s42/best_weights.npz"),
    ("v3_full_s42", "runs/v3_full_s42/best_weights.npz"),
    ("v4_self_u160", "runs/v4_self_spec/best_weights.npz"),
    ("v4_cross_u200", "runs/v4_cross_spec/ckpt_u200.npz"),
]

for name, path in ckpts:
    with np.load(ROOT / path, allow_pickle=False) as w:
        actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})
    per_map = {}
    tot_rw = 0
    tot_pc = 0
    for m in maps:
        s_list = []
        for sw in (False, True):
            env = FastOvercookedEnv(m)
            obs = env.reset(np.random.default_rng(1000), swap_starts=sw)
            tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
            h0, h1 = actor.init_hidden(1), actor.init_hidden(1)
            geo = kc.get_map_geo(obs["walls"], obs["objects"])
            sp = 0.0
            for _ in range(400):
                sts = [int(obs["pot_timers"][y, x]) for x, y in geo.pots]
                tot_rw += sum(1 for st in sts if st == 0)
                min_ac = min((st for st in sts if st <= 20), default=99)
                for j in (0, 1):
                    if int(obs["players"][j]["inventory"]) == 5 and min_ac > 5:
                        tot_pc += 1
                f0, v0, tg0, _, pot0 = kc.extract_state_and_targets(obs, 0, tr0, geo=geo)
                f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
                lg0, h0 = actor.step(f0[None, :], v0[None, :], h0)
                lg1, h1 = actor.step(f1[None, :], v1[None, :], h1)
                a0 = kc.execute_macro_action(int(np.argmax(lg0[0])), obs, 0, tg0, geo, pot0, tr0, None)
                a1 = kc.execute_macro_action(int(np.argmax(lg1[0])), obs, 1, tg1, geo, pot1, tr1, None)
                obs, r, _, _ = env.step(a0, a1)
                sp += r
            s_list.append(sp)
        per_map[m["id"]] = float(np.mean(s_list))
    # Official family-weighted self mean
    fams = {}
    for m in maps:
        fams.setdefault(m["family"], []).append(per_map[m["id"]])
    fam_mean = float(np.mean([np.mean(v) for v in fams.values()]))
    print(f"{name:14s} | fam_self={fam_mean:6.3f} | ReadyW/ep={tot_rw/20:4.1f} PlCmp/ep={tot_pc/20:4.1f} | " +
          " ".join(f"{k[:6]}={v:.1f}" for k, v in per_map.items()))
