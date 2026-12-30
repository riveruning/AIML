"""Measure exact 1-CPU agent inference time vs JaxMARL Engine time on 16 episodes (5 representative OJ conditions)."""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arena.engine import Engine
from eval_bench import GreedyWrapper, run_condition
from nn_policy import NumpyRecurrentActor
from partner_bots import FrozenRLBot
from submission import Agent


class RLBotBatchWrapper:
    def __init__(self, weights_path):
        self.actor = NumpyRecurrentActor(weights_path)
        self.bots = []

    def reset(self, episode_seeds, role):
        self.bots = [FrozenRLBot(self.actor, temperature=0.20) for _ in episode_seeds]
        for b, s in zip(self.bots, episode_seeds):
            b.reset(int(s), int(role))

    def act_batch(self, observations):
        return [int(b.act(o)) for b, o in zip(self.bots, observations)]


maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
for mid, mode in [
    ("cramped_room", "self"),
    ("known-multiroom", "self"),
    ("asymm_advantages", "greedy"),
    ("known-ring", "greedy"),
    ("known-ring", "rl_v2base"),
]:
    m = maps[mid]
    eng = Engine(m)
    t0 = time.perf_counter()
    if mode == "self":
        res = run_condition(eng, m, Agent(str(ROOT / "src")), Agent(str(ROOT / "src")), episodes=16, base_seed=2000, swap_starts=False)
        ag_t = res["t0_inf"] + res["t1_inf"]
    elif mode == "greedy":
        res = run_condition(eng, m, Agent(str(ROOT / "src")), GreedyWrapper("balanced"), episodes=16, base_seed=3000, swap_starts=True)
        ag_t = res["t0_inf"]
    else:
        res = run_condition(eng, m, Agent(str(ROOT / "src")), RLBotBatchWrapper(ROOT / "runs/v2_base_s42/best_weights.npz"), episodes=16, base_seed=3000, swap_starts=True)
        ag_t = res["t0_inf"]
    wall = time.perf_counter() - t0
    print(f"{mid:18s} ({mode:9s}): mean={res['mean']:5.2f} | agent_inf={ag_t:6.2f}s | max_b={res['max_batch_s']*1000:6.1f}ms | wall={wall:6.2f}s", flush=True)
