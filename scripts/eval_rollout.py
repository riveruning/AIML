"""Fast parallel 16-core evaluator for Dual-Specialist RL + Chunked Self-Beam + Closed-Loop Cross-MPC.
Matches eval_bench.py spawn semantics (random_spawn=(spec['source']=='generated')).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse, json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arena.maps import FAMILIES, generate
from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
from policy_lib import greedy
import rl_rollout_planner as rp

HELD_OUT_SEEDS = {
    "open": [1001, 1002],
    "ring": [1101, 1102],
    "bottleneck": [1201, 1202],
    "handoff": [1301, 1302],
    "multiroom": [1401, 1402],
}


def _run_cond(args):
    (tag, spec, w_self, w_cross, port_ws, partner_spec, role_of_agent, episodes,
     base_seed, swap_starts, use_rollout, horizon, prior_w, self_rollout, rl_cross_ro) = args
    a_self = NumpyRecurrentActor(w_self)
    a_cross = NumpyRecurrentActor(w_cross)
    actors_self = [NumpyRecurrentActor(w) for w in port_ws] if port_ws else [a_self, a_cross]
    p_actor = NumpyRecurrentActor(partner_spec[1]) if (isinstance(partner_spec, tuple) and partner_spec[0] == "rl") else None

    envs = [FastOvercookedEnv(spec) for _ in range(episodes)]
    rand_sp = (spec.get("source") == "generated")
    obs = [e.reset(np.random.default_rng(base_seed + i), random_spawn=rand_sp, swap_starts=(swap_starts and (i % 2 == 1)))
           for i, e in enumerate(envs)]
    spawns = [(tuple(o["players"][0]["position"]), tuple(o["players"][1]["position"])) for o in obs]
    uniq_sorted = sorted(set(spawns))
    rank_map = {sp: idx for idx, sp in enumerate(uniq_sorted)}
    uniq_sp = len(uniq_sorted)

    rngs = [[np.random.default_rng(base_seed + 1000 + 2 * i + r) for i in range(episodes)] for r in (0, 1)]
    trackers = [[kc.EpisodeTracker(r) for _ in range(episodes)] for r in (0, 1)]

    hs_self = [a_self.init_hidden(episodes), a_self.init_hidden(episodes)]
    hs_cross = [a_cross.init_hidden(episodes), a_cross.init_hidden(episodes)]
    h_p = p_actor.init_hidden(episodes) if p_actor is not None else None
    caches = [{}, {}]
    ctrls = [
        [rp.DualEpisodeController(r, i, a_self, a_cross, actors_self=actors_self,
                                  use_rollout=use_rollout, horizon=horizon, prior_weight=prior_w,
                                  self_rollout=self_rollout, rl_cross_rollout=rl_cross_ro,
                                  shared_chunk_cache=caches[r], n_unique_batch=uniq_sp,
                                  spawn_rank=rank_map[spawns[i]])
         for i in range(episodes)]
        for r in (0, 1)
    ]

    soups = np.zeros(episodes, dtype=float)
    t_inf = 0.0
    max_batch = 0.0
    mism_tot = 0

    for _ in range(400):
        acts = [None, None]
        for r in (0, 1):
            is_ours = (partner_spec == "self") or (r == role_of_agent)
            if is_ours:
                ts = time.perf_counter()
                obs_arr = np.empty((episodes, kc.OBS_DIM), dtype=np.float32)
                val_arr = np.empty((episodes, kc.NUM_MACRO_ACTIONS), dtype=np.bool_)
                meta = []
                for i in range(episodes):
                    f, v, tg, geo, pot = kc.extract_state_and_targets(obs[i], r, trackers[r][i])
                    obs_arr[i] = f
                    val_arr[i] = v
                    meta.append((tg, geo, pot))
                lgs, hs_self[r] = a_self.step(obs_arr, val_arr, hs_self[r])
                lgc, hs_cross[r] = a_cross.step(obs_arr, val_arr, hs_cross[r])
                out_a = []
                for i in range(episodes):
                    tg, geo, pot = meta[i]
                    a = ctrls[r][i].choose_action(
                        obs[i], geo, trackers[r][i], tg, pot, a_self, a_cross,
                        lgs[i], hs_self[r][i], lgc[i], hs_cross[r][i],
                        val_arr[i], obs_arr[i], rngs[r][i],
                    )
                    out_a.append(a)
                dt = time.perf_counter() - ts
                if r == role_of_agent or partner_spec == "self":
                    t_inf += dt
                    if dt > max_batch:
                        max_batch = dt
                acts[r] = out_a
            elif isinstance(partner_spec, tuple) and partner_spec[0] == "rl":
                obs_arr = np.empty((episodes, kc.OBS_DIM), dtype=np.float32)
                val_arr = np.empty((episodes, kc.NUM_MACRO_ACTIONS), dtype=np.bool_)
                meta = []
                for i in range(episodes):
                    f, v, tg, geo, pot = kc.extract_state_and_targets(obs[i], r, trackers[r][i])
                    obs_arr[i] = f
                    val_arr[i] = v
                    meta.append((tg, geo, pot))
                ma_list, h_p = p_actor.act_greedy_or_sample(obs_arr, val_arr, h_p, temperature=0.15, rngs=rngs[r])
                acts[r] = [kc.execute_macro_action(ma_list[i], obs[i], r, meta[i][0], meta[i][1], meta[i][2], trackers[r][i], rngs[r][i]) for i in range(episodes)]
            else:
                acts[r] = [greedy(obs[i], r, rngs[r][i], partner_spec) for i in range(episodes)]

        next_obs = []
        for i, e in enumerate(envs):
            o, rew, _, _ = e.step(acts[0][i], acts[1][i])
            soups[i] += rew
            next_obs.append(o)
        obs = next_obs

    if partner_spec == "self":
        mism_tot = sum(c.self_mismatches for r in (0, 1) for c in ctrls[r])
    return tag, float(soups.mean()), float((soups == 0).mean()), t_inf, max_batch, mism_tot


def load_w(path):
    with np.load(path, allow_pickle=False) as w:
        return {k: np.asarray(w[k], dtype=np.float32) for k in w.files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-weights", required=True)
    ap.add_argument("--cross-weights", required=True)
    ap.add_argument("--portfolio", nargs="*", default=None)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--use-rollout", action="store_true")
    ap.add_argument("--self-rollout", action="store_true")
    ap.add_argument("--rl-cross-rollout", action="store_true")
    ap.add_argument("--horizon", type=int, default=34)
    ap.add_argument("--prior", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--with-rl", action="store_true")
    args = ap.parse_args()

    ws = load_w(ROOT / args.self_weights)
    wc = load_w(ROOT / args.cross_weights)
    port_ws = [load_w(ROOT / p) for p in args.portfolio] if args.portfolio else [ws, wc]
    known = json.loads((ROOT / "public-maps.json").read_text())
    transfer = [generate(fam, s, name=f"val-{fam}-{s}") for fam in FAMILIES for s in HELD_OUT_SEEDS[fam]]
    partners = {f"greedy_{s}": s for s in ("balanced", "delivery", "patient")}
    if args.with_rl:
        partners["unseen_v1_base"] = ("rl", load_w(ROOT / "runs/baseline_s101/best_weights.npz"))
        partners["unseen_v2_base"] = ("rl", load_w(ROOT / "runs/v2_base_s42/best_weights.npz"))

    tasks = []
    for m in known:
        tasks.append((("self", m["id"], m["family"]), m, ws, wc, port_ws, "self", 0, args.episodes, 2000, False, args.use_rollout, args.horizon, args.prior, args.self_rollout, args.rl_cross_rollout))
        for pn, ps in partners.items():
            tasks.append((("cross", m["id"], m["family"], pn, 0), m, ws, wc, port_ws, ps, 0, args.episodes, 3000, True, args.use_rollout, args.horizon, args.prior, args.self_rollout, args.rl_cross_rollout))
            tasks.append((("cross", m["id"], m["family"], pn, 1), m, ws, wc, port_ws, ps, 1, args.episodes, 4000, True, args.use_rollout, args.horizon, args.prior, args.self_rollout, args.rl_cross_rollout))
    for m in transfer:
        tasks.append((("trans_self", m["id"], m["family"]), m, ws, wc, port_ws, "self", 0, args.episodes, 5000, False, args.use_rollout, args.horizon, args.prior, args.self_rollout, args.rl_cross_rollout))
        for pn, ps in partners.items():
            tasks.append((("trans_cross", m["id"], m["family"], pn, 0), m, ws, wc, port_ws, ps, 0, args.episodes, 6000, True, args.use_rollout, args.horizon, args.prior, args.self_rollout, args.rl_cross_rollout))
            tasks.append((("trans_cross", m["id"], m["family"], pn, 1), m, ws, wc, port_ws, ps, 1, args.episodes, 7000, True, args.use_rollout, args.horizon, args.prior, args.self_rollout, args.rl_cross_rollout))

    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(processes=args.workers) as pool:
        results = pool.map(_run_cond, tasks)

    self_fam = {f: [] for f in FAMILIES}
    cross_map_p = {}
    t_self = {}
    t_cross = {}
    zeros = []
    self_map = {}
    max_inf = 0.0
    max_inf_tag = None
    max_b = 0.0
    tot_mism = 0

    for tag, mean_s, zr, ti, mb, mm in results:
        zeros.append(zr)
        tot_mism += mm
        if ti > max_inf:
            max_inf = ti
            max_inf_tag = tag
        max_b = max(max_b, mb)
        if tag[0] == "self":
            _, mid, fam = tag
            self_fam[fam].append(mean_s)
            self_map[mid] = mean_s
        elif tag[0] == "cross":
            _, mid, fam, pn, role = tag
            cross_map_p.setdefault((mid, fam), {}).setdefault(pn, []).append(mean_s)
        elif tag[0] == "trans_self":
            _, mid, fam = tag
            t_self[(mid, fam)] = mean_s
        elif tag[0] == "trans_cross":
            _, mid, fam, pn, role = tag
            t_cross.setdefault((mid, fam), {}).setdefault(pn, []).append(mean_s)

    cross_fam = {f: [] for f in FAMILIES}
    cross_map = {}
    for (mid, fam), pd in cross_map_p.items():
        v = float(np.mean([np.mean(rs) for rs in pd.values()]))
        cross_fam[fam].append(v)
        cross_map[mid] = v

    trans_fam = {f: [] for f in FAMILIES}
    t_self_fam = {f: [] for f in FAMILIES}
    t_cross_fam = {f: [] for f in FAMILIES}
    for (mid, fam), sv in t_self.items():
        cv = float(np.mean([np.mean(rs) for rs in t_cross[(mid, fam)].values()]))
        t_self_fam[fam].append(sv)
        t_cross_fam[fam].append(cv)
        trans_fam[fam].append(0.5 * sv + 0.5 * cv)

    m_self = float(np.mean([np.mean(v) for v in self_fam.values()]))
    m_cross = float(np.mean([np.mean(v) for v in cross_fam.values()]))
    m_trans = float(np.mean([np.mean(v) for v in trans_fam.values()]))
    B = (2.0 * m_self + 3.0 * m_cross + 2.0 * m_trans) / 7.0

    est_16_s = max_inf * (16.0 / args.episodes)
    tot_inf_16_s = sum(r[3] * (16.0 / args.episodes) for r in results)
    lbl = f"MPC_V5(H={args.horizon})" if args.use_rollout else "PURE_RL"
    print(f"[{lbl:16s}] B={B:6.3f} | self={m_self:6.3f} cross={m_cross:6.3f} trans={m_trans:6.3f} "
          f"(ts={np.mean([np.mean(v) for v in t_self_fam.values()]):.2f} tc={np.mean([np.mean(v) for v in t_cross_fam.values()]):.2f}) | "
          f"zero={100*np.mean(zeros):.1f}% mism={tot_mism} | est16_max={est_16_s:.1f}s est16_tot={tot_inf_16_s/60.0:.1f}m ({max_inf_tag}) max_b={1000*max_b:.1f}ms | wall={time.perf_counter()-t0:.1f}s")
    print("  fam (self/cross/trans):", " | ".join(f"{f}:{np.mean(self_fam[f]):.2f}/{np.mean(cross_fam[f]):.2f}/{np.mean(trans_fam[f]):.2f}" for f in FAMILIES))
    print("  known maps:", " ".join(f"{m['id']}={self_map[m['id']]:.1f}/{cross_map[m['id']]:.1f}" for m in known))
