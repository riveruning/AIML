"""Verify bit-exactness of MicroSim vs official JaxMARL Engine across 4 maps (including self_mismatches!)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena.engine import Engine
from submission import Agent

maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
for mid in ("cramped_room", "known-open", "known-ring", "known-bottleneck", "known-multiroom"):
    m = maps[mid]
    eng = Engine(m)
    obs = eng.reset(dict(env_seeds=[2000 + i for i in range(4)], random_spawn=(m["source"] == "generated"), swap_starts=False))
    a0 = Agent(str(ROOT / "src"))
    a1 = Agent(str(ROOT / "src"))
    a0.reset([3000 + 2 * i for i in range(4)], 0)
    a1.reset([3000 + 2 * i + 1 for i in range(4)], 1)
    tot = np.zeros(4)
    for t in range(400):
        x0 = a0.act_batch(obs)
        x1 = a1.act_batch(obs)
        obs, r, _ = eng.step(x0, x1)
        tot += r
    mism0 = [c.self_mismatches for c in a0.controllers]
    mism1 = [c.self_mismatches for c in a1.controllers]
    sm0 = [c.is_self_mode for c in a0.controllers]
    print(f"{mid:18s} | soups={tot.tolist()} mean={tot.mean():.2f} | mism0={mism0} mism1={mism1} still_self={sm0}", flush=True)
