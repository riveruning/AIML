"""Stress-audit current src/ submission across 50 UNSEEN generated maps & 9 diverse partner types!"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arena.maps import FAMILIES, generate
from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
from partner_bots import GreedyBot, SpecialistBot, FrozenRLBot
from submission import Agent


def _make_partner(pkind, w_dict=None):
    if pkind == "self":
        return None
    if pkind.startswith("greedy_"):
        st = pkind.split("_", 1)[1]
        if st == "laggy":
            return GreedyBot("balanced", extra_idle=0.30)
        return GreedyBot(st)
    if pkind == "spec_onion":
        return SpecialistBot("onion")
    if pkind == "spec_delivery":
        return SpecialistBot("delivery")
    if pkind == "idle":
        return "idle"
    if pkind == "random":
        return "random"
    if pkind.startswith("rl_"):
        return FrozenRLBot(NumpyRecurrentActor(w_dict), temperature=0.20)
    raise ValueError(pkind)


def _run_one(args):
    tag, spec, pkind, w_dict, role, seed, episodes = args
    envs = [FastOvercookedEnv(spec) for _ in range(episodes)]
    rand_sp = (spec.get("source") == "generated")
    obs = [e.reset(np.random.default_rng(seed + i), random_spawn=rand_sp, swap_starts=(pkind != "self" and i % 2 == 1))
           for i, e in enumerate(envs)]
    ag0 = Agent(str(ROOT / "src"))
    ag0.reset([seed + 1000 + 2 * i for i in range(episodes)], 0 if pkind == "self" else role)
    if pkind == "self":
        ag1 = Agent(str(ROOT / "src"))
        ag1.reset([seed + 1000 + 2 * i + 1 for i in range(episodes)], 1)
        pbots = None
    else:
        ag1 = None
        pbots = [_make_partner(pkind, w_dict) for _ in range(episodes)]
        for i, pb in enumerate(pbots):
            if hasattr(pb, "reset"):
                pb.reset(seed + 5000 + i, 1 - role)
    rngs = [np.random.default_rng(seed + 9000 + i) for i in range(episodes)]
    soups = np.zeros(episodes, dtype=float)
    for _ in range(400):
        if pkind == "self":
            a0 = ag0.act_batch(obs)
            a1 = ag1.act_batch(obs)
        else:
            am = ag0.act_batch(obs)
            ao = []
            for i, pb in enumerate(pbots):
                if pb == "idle":
                    ao.append(4)
                elif pb == "random":
                    ao.append(int(rngs[i].integers(0, 6)))
                else:
                    ao.append(int(pb.act(obs[i])))
            a0, a1 = (am, ao) if role == 0 else (ao, am)
        next_obs = []
        for i, e in enumerate(envs):
            o, r, _, _ = e.step(a0[i], a1[i])
            soups[i] += r
            next_obs.append(o)
        obs = next_obs
    return tag, float(soups.mean()), float((soups == 0).mean()), float(soups.min())


def load_w(p):
    with np.load(ROOT / p, allow_pickle=False) as w:
        return {k: np.asarray(w[k], dtype=np.float32) for k in w.files}


if __name__ == "__main__":
    known = json.loads((ROOT / "public-maps.json").read_text())
    # 1. Stress test 50 UNSEEN generated maps (10 per family, seeds 5001..5010) in Self + Greedy!
    unseen50 = [generate(f, 5000 + s, name=f"s-{f}-{s}") for f in FAMILIES for s in range(1, 11)]
    tasks = []
    for m in unseen50:
        tasks.append((("u50_self", m["family"], m["id"]), m, "self", None, 0, 2000, 4))
        tasks.append((("u50_gr", m["family"], m["id"]), m, "greedy_balanced", None, 0, 3000, 4))
        tasks.append((("u50_gr", m["family"], m["id"]), m, "greedy_balanced", None, 1, 4000, 4))

    # 2. Stress test 9 DIVERSE partner types on all 10 known maps!
    rl_w = {
        "rl_v1base": load_w("runs/baseline_s101/best_weights.npz"),
        "rl_v2base": load_w("runs/v2_base_s42/best_weights.npz"),
        "rl_v2impb": load_w("runs/v2_impb_s42/best_weights.npz"),
    }
    p_list = ["greedy_balanced", "greedy_delivery", "greedy_patient", "greedy_laggy",
              "spec_onion", "spec_delivery", "idle", "random", "rl_v1base", "rl_v2base", "rl_v2impb"]
    for m in known:
        for pk in p_list:
            wd = rl_w.get(pk)
            tasks.append((("pdiv", pk, m["family"], m["id"]), m, pk, wd, 0, 3000, 4))
            tasks.append((("pdiv", pk, m["family"], m["id"]), m, pk, wd, 1, 4000, 4))

    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(12) as pool:
        res = pool.map(_run_one, tasks)

    print(f"=== 50 UNSEEN GENERATED MAPS AUDIT (wall={time.perf_counter()-t0:.1f}s) ===")
    u_self = {f: [] for f in FAMILIES}; u_gr = {f: [] for f in FAMILIES}
    bad_maps = []
    for tag, mn, zr, mnv in res:
        if tag[0] == "u50_self":
            u_self[tag[1]].append(mn)
            if zr > 0 or mn < 5.0:
                bad_maps.append((tag, mn, zr, mnv))
        elif tag[0] == "u50_gr":
            u_gr[tag[1]].append(mn)
            if zr > 0 or mn < 4.0:
                bad_maps.append((tag, mn, zr, mnv))
    for f in FAMILIES:
        print(f"  {f:10s}: self={np.mean(u_self[f]):5.2f} (min={np.min(u_self[f]):4.1f}) | gr={np.mean(u_gr[f]):5.2f} (min={np.min(u_gr[f]):4.1f}) | 50/50={0.5*np.mean(u_self[f])+0.5*np.mean(u_gr[f]):5.2f}")
    print(f"  50-MAP TRANS MEAN = {0.5*np.mean([np.mean(v) for v in u_self.values()]) + 0.5*np.mean([np.mean(v) for v in u_gr.values()]):.3f} | weak/zero cases: {len(bad_maps)}")
    for bm in bad_maps[:15]:
        print("    WEAK:", bm)

    print("\n=== DIVERSE PARTNER CROSS-PLAY AUDIT (10 known maps, family-weighted) ===")
    by_p = {}
    for tag, mn, zr, mnv in res:
        if tag[0] == "pdiv":
            _, pk, fam, mid = tag
            by_p.setdefault(pk, {}).setdefault(fam, []).append((mn, zr))
    for pk in p_list:
        fams = by_p[pk]
        f_means = {f: float(np.mean([x[0] for x in fams[f]])) for f in FAMILIES}
        z_mean = float(np.mean([x[1] for v in fams.values() for x in v]))
        print(f"  {pk:16s}: mean={np.mean(list(f_means.values())):5.2f} zero={100*z_mean:4.1f}% | " +
              " ".join(f"{f[:4]}:{f_means[f]:5.2f}" for f in FAMILIES))
