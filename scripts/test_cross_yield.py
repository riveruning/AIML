"""Verify role-0 vs role-1 cross-play yield fix and greedy-classifier separation."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
from nn_policy import NumpyRecurrentActor
from partner_bots import GreedyBot, FrozenRLBot
from submission import Agent


def _run(args):
    mid, spec, pk, wd, role = args
    envs = [FastOvercookedEnv(spec) for _ in range(16)]
    obs = [e.reset(np.random.default_rng(3000 + role * 1000 + i), random_spawn=(spec["source"] == "generated"), swap_starts=(i % 2 == 1))
           for i, e in enumerate(envs)]
    ag = Agent(str(ROOT / "src"))
    ag.reset([3000 + 1000 * role + 2 * i for i in range(16)], role)
    if pk.startswith("greedy_"):
        pbots = [GreedyBot(pk.split("_", 1)[1]) for _ in range(16)]
    else:
        pbots = [FrozenRLBot(NumpyRecurrentActor(wd), temperature=0.20) for _ in range(16)]
    for i, pb in enumerate(pbots):
        pb.reset(5000 + i, 1 - role)
    soups = np.zeros(16)
    for _ in range(400):
        am = ag.act_batch(obs)
        ao = [int(pb.act(obs[i])) for i, pb in enumerate(pbots)]
        a0, a1 = (am, ao) if role == 0 else (ao, am)
        nobs = []
        for i, e in enumerate(envs):
            o, r, _, _ = e.step(a0[i], a1[i])
            soups[i] += r
            nobs.append(o)
        obs = nobs
    gr_pct = float(np.mean([c.partner_is_greedy for c in ag.controllers]))
    raw_r = float(np.mean([c.gr_raw_hits / max(c.gr_raw_tot, 1) for c in ag.controllers]))
    g_ema = float(np.mean([c.gr_match_ema for c in ag.controllers]))
    return mid, pk, role, float(soups.mean()), gr_pct, raw_r, g_ema


if __name__ == "__main__":
    maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
    with np.load(ROOT / "runs/v2_base_s42/best_weights.npz", allow_pickle=False) as w:
        wv2 = {k: np.asarray(w[k], dtype=np.float32) for k in w.files}
    tasks = []
    for mid in ("cramped_room", "known-ring", "coord_ring", "known-bottleneck", "known-multiroom"):
        for pk in ("greedy_balanced", "greedy_delivery", "greedy_patient", "rl_v2base"):
            for r in (0, 1):
                tasks.append((mid, maps[mid], pk, wv2 if pk == "rl_v2base" else None, r))
    with mp.get_context("spawn").Pool(12) as pool:
        res = pool.map(_run, tasks)
    by = {}
    for mid, pk, r, mn, gp, rr, ge in res:
        by[(mid, pk, r)] = (mn, gp, rr, ge)
    for mid in ("cramped_room", "known-ring", "coord_ring", "known-bottleneck", "known-multiroom"):
        print(f"\n[{mid}]")
        for pk in ("greedy_balanced", "greedy_delivery", "greedy_patient", "rl_v2base"):
            r0 = by[(mid, pk, 0)]; r1 = by[(mid, pk, 1)]
            print(f"  {pk:16s}: r0={r0[0]:5.2f} r1={r1[0]:5.2f} avg={0.5*(r0[0]+r1[0]):5.2f} | is_gr={0.5*(r0[1]+r1[1])*100:5.1f}% raw={0.5*(r0[2]+r1[2]):.2f} ema={0.5*(r0[3]+r1[3]):.2f}")
