import json, sys, time
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4_ROOT / "src"))
sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from arena.engine import Engine
from policy_lib import greedy
from fast_env import FastOvercookedEnv

maps = json.loads((LAB4_ROOT / "public-maps.json").read_text(encoding="utf-8"))

for m in maps:
    eng = Engine(m)
    case = dict(env_seeds=[77, 88], random_spawn=(m["source"] == "generated"), swap_starts=False)
    obs_list = eng.reset(case)
    fenvs = [FastOvercookedEnv(m), FastOvercookedEnv(m)]
    for i in range(2):
        fenvs[i].load_from_obs(obs_list[i])

    rng = np.random.default_rng(123)
    tot_r_eng = np.zeros(2)
    tot_r_fast = np.zeros(2)
    for step in range(400):
        # Mix greedy (70%) and random (30%) to trigger all edge cases + deliveries!
        a0, a1 = [], []
        for i in range(2):
            if rng.random() < 0.7:
                a0.append(greedy(obs_list[i], 0, rng, "balanced"))
                a1.append(greedy(obs_list[i], 1, rng, "delivery"))
            else:
                a0.append(int(rng.integers(0, 6)))
                a1.append(int(rng.integers(0, 6)))
        obs_list, r_eng, _ = eng.step(a0, a1)
        tot_r_eng += r_eng
        for i in range(2):
            fo, rf, _, _ = fenvs[i].step(a0[i], a1[i])
            tot_r_fast[i] += rf
            assert rf == r_eng[i], f"Reward mismatch on {m['id']} step {step}: {rf} vs {r_eng[i]}"
            assert np.array_equal(fo["objects"], np.asarray(obs_list[i]["objects"])), f"Objects mismatch {m['id']} step {step}"
            # Compare pot_timers ONLY on pot cells (per lab4.pdf!)
            pots = np.asarray(obs_list[i]["objects"]) == 8
            assert np.array_equal(fo["pot_timers"][pots], np.asarray(obs_list[i]["pot_timers"])[pots]), f"Pot timer mismatch {m['id']} step {step}"
            assert fo["players"] == obs_list[i]["players"], f"Players mismatch {m['id']} step {step}: {fo['players']} vs {obs_list[i]['players']}"
    print(f"BIT-EXACT OK: {m['id']:18s} (soups={tot_r_eng.tolist()})")

# Speed test of FastOvercookedEnv!
t0 = time.perf_counter()
fe = FastOvercookedEnv(maps[0])
rng = np.random.default_rng(0)
fe.reset(rng)
for _ in range(40000):
    _, _, d, _ = fe.step(int(rng.integers(0, 6)), int(rng.integers(0, 6)))
    if d:
        fe.reset(rng)
dt = time.perf_counter() - t0
print(f"FastOvercookedEnv throughput: {40000/dt:,.0f} steps/sec ({dt:.2f}s for 100 episodes)")
