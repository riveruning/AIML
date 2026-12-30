"""Fast per-map comparison of Pure RL (v4_cross) vs current Rollout on all 10 known maps + 4 partners."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arena.maps import FAMILIES
from fast_env import FastOvercookedEnv
from nn_policy import NumpyRecurrentActor
from partner_bots import GreedyBot, SpecialistBot, FrozenRLBot
from submission import Agent


def _run(args):
    mid, spec, pk, w_dict, role, use_ro = args
    envs = [FastOvercookedEnv(spec) for _ in range(8)]
    rand_sp = (spec.get("source") == "generated")
    obs = [e.reset(np.random.default_rng(3000 + role * 1000 + i), random_spawn=rand_sp, swap_starts=(i % 2 == 1))
           for i, e in enumerate(envs)]
    ag = Agent(str(ROOT / "src"))
    if not use_ro:
        ag.use_rollout = False
        ag.cross_rollout = False
        ag.rl_cross_rollout = False
    ag.reset([3000 + 1000 * role + 2 * i for i in range(8)], role)
    if pk.startswith("greedy_"):
        st = pk.split("_", 1)[1]
        pbots = [GreedyBot("balanced", extra_idle=0.30) if st == "laggy" else GreedyBot(st) for _ in range(8)]
    elif pk == "spec_onion":
        pbots = [SpecialistBot("onion") for _ in range(8)]
    elif pk == "rl_v2base":
        pbots = [FrozenRLBot(NumpyRecurrentActor(w_dict), temperature=0.20) for _ in range(8)]
    else:
        pbots = ["idle"] * 8
    for i, pb in enumerate(pbots):
        if hasattr(pb, "reset"):
            pb.reset(5000 + i, 1 - role)
    soups = np.zeros(8)
    t0 = time.perf_counter()
    for _ in range(400):
        am = ag.act_batch(obs)
        ao = [4 if pb == "idle" else int(pb.act(obs[i])) for i, pb in enumerate(pbots)]
        a0, a1 = (am, ao) if role == 0 else (ao, am)
        obs = [e.step(a0[i], a1[i])[0] for i, e in enumerate(envs)]
    # wait we need reward! redo properly
    return None


def _run_ok(args):
    mid, spec, pk, w_dict, role, use_ro = args
    envs = [FastOvercookedEnv(spec) for _ in range(8)]
    rand_sp = (spec.get("source") == "generated")
    obs = [e.reset(np.random.default_rng(3000 + role * 1000 + i), random_spawn=rand_sp, swap_starts=(i % 2 == 1))
           for i, e in enumerate(envs)]
    ag = Agent(str(ROOT / "src"))
    if not use_ro:
        ag.use_rollout = False
        ag.cross_rollout = False
        ag.rl_cross_rollout = False
    ag.reset([3000 + 1000 * role + 2 * i for i in range(8)], role)
    if pk.startswith("greedy_"):
        st = pk.split("_", 1)[1]
        pbots = [GreedyBot("balanced", extra_idle=0.30) if st == "laggy" else GreedyBot(st) for _ in range(8)]
    elif pk == "spec_onion":
        pbots = [SpecialistBot("onion") for _ in range(8)]
    elif pk == "rl_v2base":
        pbots = [FrozenRLBot(NumpyRecurrentActor(w_dict), temperature=0.20) for _ in range(8)]
    else:
        pbots = ["idle"] * 8
    for i, pb in enumerate(pbots):
        if hasattr(pb, "reset"):
            pb.reset(5000 + i, 1 - role)
    soups = np.zeros(8)
    t0 = time.perf_counter()
    for _ in range(400):
        am = ag.act_batch(obs)
        ao = [4 if pb == "idle" else int(pb.act(obs[i])) for i, pb in enumerate(pbots)]
        a0, a1 = (am, ao) if role == 0 else (ao, am)
        nobs = []
        for i, e in enumerate(envs):
            o, r, _, _ = e.step(a0[i], a1[i])
            soups[i] += r
            nobs.append(o)
        obs = nobs
    return mid, spec["family"], pk, role, use_ro, float(soups.mean()), time.perf_counter() - t0


if __name__ == "__main__":
    known = json.loads((ROOT / "public-maps.json").read_text())
    with np.load(ROOT / "runs/v2_base_s42/best_weights.npz", allow_pickle=False) as w:
        w_v2 = {k: np.asarray(w[k], dtype=np.float32) for k in w.files}
    tasks = []
    for m in known:
        for pk in ("greedy_balanced", "greedy_laggy", "rl_v2base", "idle"):
            wd = w_v2 if pk == "rl_v2base" else None
            for role in (0, 1):
                for use_ro in (False, True):
                    tasks.append((m["id"], m, pk, wd, role, use_ro))
    with mp.get_context("spawn").Pool(12) as pool:
        res = pool.map(_run_ok, tasks)

    by = {}
    for mid, fam, pk, role, use_ro, mn, dt in res:
        by.setdefault((pk, mid, fam), {}).setdefault(use_ro, []).append((mn, dt))

    for pk in ("greedy_balanced", "greedy_laggy", "rl_v2base", "idle"):
        print(f"\n=== {pk} (8 eps x 2 roles, Pure RL vs Rollout) ===")
        fam_f = {f: [] for f in FAMILIES}; fam_t = {f: [] for f in FAMILIES}
        tot_dt = []
        for m in known:
            mid, fam = m["id"], m["family"]
            mf = np.mean([x[0] for x in by[(pk, mid, fam)][False]])
            mt = np.mean([x[0] for x in by[(pk, mid, fam)][True]])
            dt = np.mean([x[1] for x in by[(pk, mid, fam)][True]])
            tot_dt.append(dt)
            fam_f[fam].append(mf); fam_t[fam].append(mt)
            print(f"  {mid:18s} ({fam:10s}): pure={mf:5.2f} -> ro={mt:5.2f} ({mt-mf:+5.2f}) | 8ep_dt={dt:4.2f}s (16ep~{2*dt:4.1f}s)")
        pf = np.mean([np.mean(v) for v in fam_f.values()])
        pt = np.mean([np.mean(v) for v in fam_t.values()])
        print(f"  FAMILY-WEIGHTED MEAN: pure={pf:.3f} -> ro={pt:.3f} ({pt-pf:+.3f}) | avg 16ep~{2*np.mean(tot_dt):.1f}s")
