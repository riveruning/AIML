"""Print layout & trace of counter_circuit, known-bottleneck, known-multiroom to see true high-throughput routes!"""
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
with np.load(ROOT / "runs/v3_full_s42/best_weights.npz", allow_pickle=False) as w:
    actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

for mid in ("counter_circuit", "known-bottleneck", "known-multiroom", "known-ring"):
    m = maps[mid]
    print(f"\n=== {mid} ===")
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(1000), swap_starts=False)
    sym = {0: ".", 2: "#", 4: "O", 6: "B", 7: "X", 8: "P"}
    for y in range(obs["walls"].shape[0]):
        print("  " + "".join(sym.get(int(obs["objects"][y, x]), " ") if obs["walls"][y, x] else "." for x in range(obs["walls"].shape[1])))
    geo = kc.get_map_geo(obs["walls"], obs["objects"])
    print(f"  p0={obs['players'][0]['position']} p1={obs['players'][1]['position']} pots={geo.pots} O={geo.onion_piles} B={geo.plate_piles} X={geo.goals}")
    print(f"  bridge_counters={geo.bridge_counters}")
    tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
    h0, h1 = actor.init_hidden(1), actor.init_hidden(1)
    tot = 0
    for t in range(400):
        f0, v0, tg0, _, pot0 = kc.extract_state_and_targets(obs, 0, tr0, geo=geo)
        f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
        lg0, h0 = actor.step(f0[None, :], v0[None, :], h0)
        lg1, h1 = actor.step(f1[None, :], v1[None, :], h1)
        ma0, ma1 = int(np.argmax(lg0[0])), int(np.argmax(lg1[0]))
        a0 = kc.execute_macro_action(ma0, obs, 0, tg0, geo, pot0, tr0, None)
        a1 = kc.execute_macro_action(ma1, obs, 1, tg1, geo, pot1, tr1, None)
        obs, r, _, _ = env.step(a0, a1)
        tot += r
        if t in (15, 30, 50, 80, 120):
            ps = [int(obs["pot_timers"][y, x]) for x, y in geo.pots]
            br_objs = [(c, int(obs["objects"][c[1], c[0]])) for c in geo.bridge_counters if int(obs["objects"][c[1], c[0]]) != 2]
            print(f"  t={t:3d} p0={obs['players'][0]['position']}({obs['players'][0]['inventory']},ma={ma0}) "
                  f"p1={obs['players'][1]['position']}({obs['players'][1]['inventory']},ma={ma1}) pots={ps} br={br_objs} tot={tot}")
    print(f"  RL pure tot={tot}")
