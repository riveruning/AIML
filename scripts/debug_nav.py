import json, sys, numpy as np
from pathlib import Path
LAB4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4 / "src"))
sys.path.insert(0, str(LAB4 / "scripts"))
from fast_env import FastOvercookedEnv
from eval_fast import SanityMacroAgent

maps = {m["id"]: m for m in json.loads((LAB4 / "public-maps.json").read_text())}
for mid in ["cramped_room", "known-ring", "known-multiroom"]:
    print("===", mid, "===")
    env = FastOvercookedEnv(maps[mid])
    obs = env.reset(np.random.default_rng(42))
    a0, a1 = SanityMacroAgent(), SanityMacroAgent()
    a0.reset([10], 0); a1.reset([11], 1)
    for t in range(40):
        p0 = a0.act_batch([obs])[0]; p1 = a1.act_batch([obs])[0]
        if t < 30:
            pl = obs["players"]
            pots = [(p, int(obs["pot_timers"][p[1], p[0]])) for p in env.pots]
            print(f"t={t:2d} p0=({pl[0]['position']},{pl[0]['direction']},{pl[0]['inventory']}) a0={p0} stk0={a0.trackers[0].my_stuck} | p1=({pl[1]['position']},{pl[1]['direction']},{pl[1]['inventory']}) a1={p1} stk1={a1.trackers[0].my_stuck} | pots={pots}")
        obs, r, _, _ = env.step(p0, p1)
