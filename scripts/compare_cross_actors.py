"""Fast head-to-head comparison of v4_cross_u200, v6_robust_cross, and 2-actor ensemble across 50 unseen maps + 11 partners."""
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


def load_w(p):
    with np.load(ROOT / p, allow_pickle=False) as w:
        return {k: np.asarray(w[k], dtype=np.float32) for k in w.files}


def _make_partner(pk, w_dict=None):
    if pk.startswith("greedy_"):
        st = pk.split("_", 1)[1]
        return GreedyBot("balanced", extra_idle=0.30) if st == "laggy" else GreedyBot(st)
    if pk == "spec_onion": return SpecialistBot("onion")
    if pk == "spec_delivery": return SpecialistBot("delivery")
    if pk in ("idle", "random"): return pk
    if pk.startswith("rl_"): return FrozenRLBot(NumpyRecurrentActor(w_dict), temperature=0.20)
    raise ValueError(pk)


def _eval_one(args):
    tag, cand_name, w_list, spec, pk, p_w, role, episodes = args
    actors = [NumpyRecurrentActor(w) for w in w_list]
    envs = [FastOvercookedEnv(spec) for _ in range(episodes)]
    rand_sp = (spec.get("source") == "generated")
    obs = [e.reset(np.random.default_rng(3000 + role * 1000 + i), random_spawn=rand_sp, swap_starts=(i % 2 == 1))
           for i, e in enumerate(envs)]
    trs = [kc.EpisodeTracker(role) for _ in range(episodes)]
    hs = [a.init_hidden(episodes) for a in actors]
    pbots = [_make_partner(pk, p_w) for _ in range(episodes)]
    for i, pb in enumerate(pbots):
        if hasattr(pb, "reset"): pb.reset(5000 + i, 1 - role)
    rngs = [np.random.default_rng(9000 + i) for i in range(episodes)]
    soups = np.zeros(episodes, dtype=float)
    for _ in range(400):
        obs_arr = np.empty((episodes, kc.OBS_DIM), dtype=np.float32)
        val_arr = np.empty((episodes, kc.NUM_MACRO_ACTIONS), dtype=np.bool_)
        meta = []
        for i in range(episodes):
            f, v, tg, geo, pot = kc.extract_state_and_targets(obs[i], role, trs[i])
            obs_arr[i] = f; val_arr[i] = v; meta.append((tg, geo, pot))
        if len(actors) == 1:
            lgs, hs[0] = actors[0].step(obs_arr, val_arr, hs[0])
        else:
            lp_sum = np.zeros((episodes, kc.NUM_MACRO_ACTIONS), dtype=np.float64)
            for k, a in enumerate(actors):
                lg, hs[k] = a.step(obs_arr, val_arr, hs[k])
                lg64 = lg.astype(np.float64); lg64 -= lg64.max(axis=-1, keepdims=True)
                lse = np.log(np.maximum(np.sum(np.where(val_arr, np.exp(lg64), 0.0), axis=-1, keepdims=True), 1e-30))
                lp_sum += (lg64 - lse)
            lgs = np.where(val_arr, lp_sum.astype(np.float32), -1e9)
        mas = np.argmax(lgs, axis=-1).tolist()
        am = [kc.execute_macro_action(mas[i], obs[i], role, meta[i][0], meta[i][1], meta[i][2], trs[i], None) for i in range(episodes)]
        ao = [4 if pb == "idle" else (int(rngs[i].integers(0, 6)) if pb == "random" else int(pb.act(obs[i]))) for i, pb in enumerate(pbots)]
        a0, a1 = (am, ao) if role == 0 else (ao, am)
        nobs = []
        for i, e in enumerate(envs):
            o, r, _, _ = e.step(a0[i], a1[i])
            soups[i] += r; nobs.append(o)
        obs = nobs
    return cand_name, tag, float(soups.mean()), float((soups == 0).mean())


if __name__ == "__main__":
    w_v4 = load_w("runs/v4_cross_spec/ckpt_u200.npz")
    w_v6 = load_w("runs/v6_robust_cross/best_weights.npz")
    w_v3 = load_w("runs/v3_full_s42/best_weights.npz")
    cands = {
        "v4_cross": [w_v4],
        "v6_robust": [w_v6],
        "ens_v4_v6": [w_v4, w_v6],
        "ens_v3_v4_v6": [w_v3, w_v4, w_v6],
    }
    known = json.loads((ROOT / "public-maps.json").read_text())
    unseen50 = [generate(f, 5000 + s, name=f"s-{f}-{s}") for f in FAMILIES for s in range(1, 11)]
    rl_w = {
        "rl_v1base": load_w("runs/baseline_s101/best_weights.npz"),
        "rl_v2base": load_w("runs/v2_base_s42/best_weights.npz"),
        "rl_v2impb": load_w("runs/v2_impb_s42/best_weights.npz"),
    }
    p_list = ["greedy_balanced", "greedy_delivery", "greedy_patient", "greedy_laggy",
              "spec_onion", "spec_delivery", "idle", "random", "rl_v1base", "rl_v2base", "rl_v2impb"]

    tasks = []
    for cn, wl in cands.items():
        for m in unseen50:
            for r in (0, 1):
                tasks.append((("u50_gr", m["family"]), cn, wl, m, "greedy_balanced", None, r, 4))
        for m in known:
            for pk in p_list:
                for r in (0, 1):
                    tasks.append((("pdiv", pk, m["family"]), cn, wl, m, pk, rl_w.get(pk), r, 4))

    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(14) as pool:
        res = pool.map(_eval_one, tasks)
    print(f"Done in {time.perf_counter()-t0:.1f}s")

    for cn in cands:
        u50 = {f: [] for f in FAMILIES}
        pdiv = {}
        for c, tag, mn, zr in res:
            if c != cn: continue
            if tag[0] == "u50_gr": u50[tag[1]].append(mn)
            else: pdiv.setdefault(tag[1], {}).setdefault(tag[2], []).append((mn, zr))
        u50_m = np.mean([np.mean(v) for v in u50.values()])
        gr3 = np.mean([np.mean([np.mean([x[0] for x in pdiv[pk][f]]) for f in FAMILIES]) for pk in ("greedy_balanced", "greedy_delivery", "greedy_patient")])
        rl3 = np.mean([np.mean([np.mean([x[0] for x in pdiv[pk][f]]) for f in FAMILIES]) for pk in ("rl_v1base", "rl_v2base", "rl_v2impb")])
        quirk = np.mean([np.mean([np.mean([x[0] for x in pdiv[pk][f]]) for f in FAMILIES]) for pk in ("greedy_laggy", "spec_onion", "spec_delivery", "idle", "random")])
        all11 = np.mean([np.mean([np.mean([x[0] for x in pdiv[pk][f]]) for f in FAMILIES]) for pk in p_list])
        print(f"\n[{cn:14s}] u50_gr={u50_m:.3f} | gr3={gr3:.3f} | rl3={rl3:.3f} | quirk5={quirk:.3f} | ALL11={all11:.3f}")
        print("  u50_gr fams: " + " ".join(f"{f[:4]}:{np.mean(u50[f]):5.2f}" for f in FAMILIES))
        for pk in p_list:
            fm = np.mean([np.mean([x[0] for x in pdiv[pk][f]]) for f in FAMILIES])
            zm = np.mean([x[1] for f in FAMILIES for x in pdiv[pk][f]])
            print(f"    {pk:16s}: {fm:5.2f} (z={100*zm:4.1f}%)")
