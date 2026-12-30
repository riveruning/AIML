"""Autopsy exact trajectories and wasted-action stats of our agent vs real ReferenceAgent(mode='ppo') MLP teacher."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arena.engine import Engine
from policy_lib import ReferenceAgent
from submission import Agent

maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
ref_dir = ROOT / "runs/mlp_teacher_s101"

for mid in ("cramped_room", "coord_ring", "known-open", "known-ring", "counter_circuit", "known-bottleneck", "known-multiroom", "forced_coord"):
    m = maps[mid]
    eng = Engine(m)
    obs = eng.reset(dict(env_seeds=[3000], random_spawn=(m["source"] == "generated"), swap_starts=False))
    ag = Agent(str(ROOT / "src"))
    ref = ReferenceAgent(ref_dir)
    ag.reset([3000], 0); ref.reset([3001], 1)
    soups = 0.0
    my_invs = {1: 0, 3: 0, 5: 0, 9: 0}
    ot_invs = {1: 0, 3: 0, 5: 0, 9: 0}
    my_stuck_tot = 0
    ready_pot_steps = 0
    cnt_items_max = 0
    snaps = []
    for t in range(400):
        a0 = ag.act_batch(obs)[0]
        a1 = ref.act_batch(obs)[0]
        o = obs[0]
        my_invs[int(o["players"][0]["inventory"])] += 1
        ot_invs[int(o["players"][1]["inventory"])] += 1
        if ag.trackers[0].my_stuck > 0:
            my_stuck_tot += 1
        pt = np.asarray(o["pot_timers"])
        ob = np.asarray(o["objects"])
        ready_pot_steps += int(np.sum((ob == 8) & (pt == 0)))
        cnt_items_max = max(cnt_items_max, int(np.sum((ob == 3) | (ob == 5) | (ob == 9))))
        if t in (80, 180, 300):
            pots = [int(pt[y, x]) for y, x in np.argwhere(ob == 8)]
            snaps.append(f"t={t}:me={o['players'][0]['position']}(i={o['players'][0]['inventory']}) ot={o['players'][1]['position']}(i={o['players'][1]['inventory']}) pots={pots} cntO={int(np.sum(ob==3))} cntB={int(np.sum(ob==5))}")
        obs, rew, _ = eng.step([a0], [a1])
        soups += float(rew[0])
    print(f"\n[{mid:16s}] soups={soups:4.1f} | my_stuck={my_stuck_tot:3d} | ReadyW={ready_pot_steps:3d} | maxCntItems={cnt_items_max} | myInv={my_invs} | otInv={ot_invs}")
    for s in snaps:
        print("  ", s)
