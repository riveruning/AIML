import json, sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fast_env import FastOvercookedEnv
from submission import Agent
from policy_lib import greedy

m = [x for x in json.loads((ROOT / "public-maps.json").read_text()) if x["id"] == "forced_coord"][0]
env = FastOvercookedEnv(m)
obs = env.reset(np.random.default_rng(42))
ag = Agent(str(ROOT / "src"))
ag.reset([42], 0)
gr = np.random.default_rng(42)
tot = 0
for t in range(400):
    a0 = ag.act_batch([obs])[0]
    a1 = greedy(obs, 1, gr)
    obs, r, _, _ = env.step(a0, a1)
    tot += r
    if t in (30, 60, 100, 150, 250, 350):
        print(t, "tot", tot, "p0", obs["players"][0]["position"], obs["players"][0]["inventory"],
              "p1", obs["players"][1]["position"], obs["players"][1]["inventory"],
              "sh", [int(obs["objects"][y, 2]) for y in (1, 2, 3)],
              "pots", [int(obs["pot_timers"][0, 3]), int(obs["pot_timers"][1, 4])])
