"""Profile 1 episode of known-multiroom self-play & known-ring greedy cross-play to find exact CPU hotspots!"""
import cProfile, pstats, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
from submission import Agent
from policy_lib import greedy

maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
m = maps["known-multiroom"]
env = FastOvercookedEnv(m)
obs = env.reset(np.random.default_rng(2000), random_spawn=True, swap_starts=False)
a0, a1 = Agent(str(ROOT / "src")), Agent(str(ROOT / "src"))
a0.reset([10], 0); a1.reset([11], 1)

pr = cProfile.Profile()
pr.enable()
for _ in range(400):
    x0 = a0.act_batch([obs])[0]
    x1 = a1.act_batch([obs])[0]
    obs, _, _, _ = env.step(x0, x1)
pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(25)
