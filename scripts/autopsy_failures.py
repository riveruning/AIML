"""Autopsy of zero-soup & weak failures across spec_onion, rl_v2impb, idle, random, and weak unseen maps!"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arena.maps import generate
from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
from partner_bots import SpecialistBot, FrozenRLBot, GreedyBot
from submission import Agent

known = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
with np.load(ROOT / "runs/v2_impb_s42/best_weights.npz", allow_pickle=False) as w:
    w_impb = {k: np.asarray(w[k], dtype=np.float32) for k in w.files}

cases = [
    ("forced_coord", "spec_onion", 0),
    ("forced_coord", "spec_onion", 1),
    ("known-handoff", "spec_onion", 0),
    ("known-handoff", "spec_onion", 1),
    ("known-handoff", "rl_v2impb", 0),
    ("known-handoff", "rl_v2impb", 1),
    ("known-ring", "idle", 0),
    ("known-ring", "idle", 1),
    ("counter_circuit", "idle", 0),
    ("known-multiroom", "idle", 0),
    ("known-multiroom", "idle", 1),
    ("known-bottleneck", "idle", 0),
    ("coord_ring", "idle", 0),
]

for mid, pk, role in cases:
    m = known[mid]
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(3000), random_spawn=(m["source"] == "generated"), swap_starts=False)
    ag = Agent(str(ROOT / "src"))
    ag.reset([4000], role)
    pb = None
    if pk == "spec_onion":
        pb = SpecialistBot("onion"); pb.reset(5000, 1 - role)
    elif pk == "rl_v2impb":
        pb = FrozenRLBot(NumpyRecurrentActor(w_impb), temperature=0.20); pb.reset(5000, 1 - role)
    tot = 0.0
    invs = {1: 0, 3: 0, 5: 0, 9: 0}
    pos_hist = []
    for t in range(400):
        am = ag.act_batch([obs])[0]
        ao = 4 if pk == "idle" else int(pb.act(obs))
        invs[int(obs["players"][role]["inventory"])] += 1
        if t in (50, 150, 300):
            pos_hist.append((t, obs["players"][role]["position"], obs["players"][role]["inventory"],
                             obs["players"][1 - role]["position"], obs["players"][1 - role]["inventory"],
                             [int(obs["pot_timers"][y, x]) for x, y in kc.get_map_geo(obs["walls"], obs["objects"]).pots]))
        a0, a1 = (am, ao) if role == 0 else (ao, am)
        obs, r, _, _ = env.step(a0, a1)
        tot += r
    if tot <= 5.0:
        print(f"LOW {mid:18s} vs {pk:10s} r={role}: soups={tot:4.1f} invs={invs} gr_flag={ag.controllers[0].partner_is_greedy}")
        for h in pos_hist:
            print(f"    t={h[0]:3d} me={h[1]}(i={h[2]}) ot={h[3]}(i={h[4]}) pots={h[5]}")
