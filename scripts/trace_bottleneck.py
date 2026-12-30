import sys, numpy as np
from pathlib import Path
LAB4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4 / "src"))
sys.path.insert(0, str(LAB4 / "scripts"))
from eval_parallel import load_known_maps
from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor

NAMES = [
    "PICK_O_P", "PICK_O_C", "PICK_B_P", "PICK_B_C", "PICK_S_C",
    "PUT_P_A", "PUT_P_B", "DROP_HP", "DROP_CLR",
    "SCOOP_A", "SCOOP_B", "DROP_HB", "DELIVER", "DROP_HS", "STAGE", "YIELD"
]

with np.load(LAB4 / "runs/full_s42/latest_weights.npz", allow_pickle=False) as d:
    w = {k: d[k] for k in d.files}
maps = {m["id"]: m for m in load_known_maps()}

for mid in ["known-bottleneck", "cramped_room", "coord_ring", "counter_circuit"]:
    print(f"\n=== TRACE {mid} self-play (latest_weights) ===")
    env = FastOvercookedEnv(maps[mid])
    obs = env.reset(np.random.default_rng(2000), random_spawn=(maps[mid]["source"] == "generated"))
    act = NumpyRecurrentActor(w)
    h = [act.init_hidden(1), act.init_hidden(1)]
    tr = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
    rng = [np.random.default_rng(10), np.random.default_rng(11)]
    tot = 0.0
    for t in range(400):
        pa, mas = [], []
        for r in (0, 1):
            f, v, tg, geo, pot = kc.extract_state_and_targets(obs, r, tr[r])
            lg, h[r] = act.step(f[None, :], v[None, :], h[r])
            ma = int(np.argmax(lg[0]))
            mas.append(ma)
            pa.append(kc.execute_macro_action(ma, obs, r, tg, geo, pot, tr[r], rng[r]))
        if (120 <= t < 150):
            pl = obs["players"]
            pots = [(pp, int(obs["pot_timers"][pp[1], pp[0]])) for pp in env.pots]
            print(f"  t={t:3d} p0=({pl[0]['position']},i={pl[0]['inventory']},{NAMES[mas[0]]},a={pa[0]}) | p1=({pl[1]['position']},i={pl[1]['inventory']},{NAMES[mas[1]]},a={pa[1]}) | pots={pots} tot={tot}")
        obs, rew, _, _ = env.step(pa[0], pa[1])
        tot += rew
    print(f"  FINAL soups on {mid}: {tot}")
