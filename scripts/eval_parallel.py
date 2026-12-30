"""Parallelized 12-core exact 3-track evaluator using FastOvercookedEnv (~4s for full benchmark!)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
if str(LAB4_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(LAB4_ROOT / "src"))
if str(LAB4_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from arena.maps import FAMILIES, generate
from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
from policy_lib import greedy

HELD_OUT_SEEDS = {
    "open": [1001, 1002],
    "ring": [1101, 1102],
    "bottleneck": [1201, 1202],
    "handoff": [1301, 1302],
    "multiroom": [1401, 1402],
}


def load_known_maps():
    return json.loads((LAB4_ROOT / "public-maps.json").read_text(encoding="utf-8"))


def load_transfer_maps():
    return [generate(fam, s, name=f"val-{fam}-{s}") for fam in FAMILIES for s in HELD_OUT_SEEDS[fam]]


def _run_one_cond(args):
    tag, spec, w_dict, partner_spec, role_of_agent, episodes, base_seed, swap_starts, temp = args
    # Support single weight dict OR list of weight dicts (log-prob ensemble identical to submission.py)
    if w_dict is None:
        actors = []
    elif isinstance(w_dict, list):
        actors = [NumpyRecurrentActor(w) for w in w_dict]
    else:
        actors = [NumpyRecurrentActor(w_dict)]
    p_actor = NumpyRecurrentActor(partner_spec[1]) if (isinstance(partner_spec, tuple) and partner_spec[0] == "rl") else None

    envs = [FastOvercookedEnv(spec) for _ in range(episodes)]
    obs = [e.reset(np.random.default_rng(base_seed + i), swap_starts=(swap_starts and (i % 2 == 1))) for i, e in enumerate(envs)]

    rngs = [[np.random.default_rng(base_seed + 1000 + 2 * i + r) for i in range(episodes)] for r in (0, 1)]
    trackers = [[kc.EpisodeTracker(r) for _ in range(episodes)] for r in (0, 1)]
    h0 = [a.init_hidden(episodes) for a in actors] if actors else None
    h1 = [a.init_hidden(episodes) for a in actors] if (actors and partner_spec == "self") else (p_actor.init_hidden(episodes) if p_actor is not None else None)

    def _ens_act(obs_arr, val_arr, hs, rng_list):
        if len(actors) == 1:
            ma, nh = actors[0].act_greedy_or_sample(obs_arr, val_arr, hs[0], temperature=temp, rngs=rng_list)
            return ma, [nh]
        avg_lp = np.zeros((episodes, 16), dtype=np.float64)
        nhs = []
        for idx_a, a in enumerate(actors):
            lg, nh = a.step(obs_arr, val_arr, hs[idx_a])
            nhs.append(nh)
            lg64 = lg.astype(np.float64)
            m = np.max(lg64, axis=-1, keepdims=True)
            lse = m + np.log(np.sum(np.exp(lg64 - m), axis=-1, keepdims=True))
            avg_lp += (lg64 - lse) / len(actors)
        avg_lp = np.where(val_arr, avg_lp, -1e9)
        if temp <= 1e-6:
            return [int(np.argmax(avg_lp[i])) for i in range(episodes)], nhs
        acts_out = []
        for i in range(episodes):
            x = avg_lp[i] / temp
            x -= np.max(x)
            p = np.where(val_arr[i], np.exp(x), 0.0)
            p /= p.sum()
            acts_out.append(int(rng_list[i].choice(16, p=p)))
        return acts_out, nhs

    soups = np.zeros(episodes, dtype=float)
    for _ in range(400):
        acts = [None, None]
        for r in (0, 1):
            is_ours = (partner_spec == "self") or (r == role_of_agent)
            if is_ours:
                h = h0 if (r == role_of_agent or r == 0) else h1
                obs_arr = np.empty((episodes, kc.OBS_DIM), dtype=np.float32)
                val_arr = np.empty((episodes, 16), dtype=np.bool_)
                meta = []
                for i in range(episodes):
                    f, v, tg, geo, pot = kc.extract_state_and_targets(obs[i], r, trackers[r][i])
                    obs_arr[i] = f
                    val_arr[i] = v
                    meta.append((tg, geo, pot))
                ma_list, nh = _ens_act(obs_arr, val_arr, h, rngs[r])
                if r == role_of_agent or r == 0:
                    h0 = nh
                else:
                    h1 = nh
                acts[r] = [kc.execute_macro_action(ma_list[i], obs[i], r, meta[i][0], meta[i][1], meta[i][2], trackers[r][i], rngs[r][i]) for i in range(episodes)]
            elif isinstance(partner_spec, tuple) and partner_spec[0] == "rl":
                obs_arr = np.empty((episodes, kc.OBS_DIM), dtype=np.float32)
                val_arr = np.empty((episodes, 16), dtype=np.bool_)
                meta = []
                for i in range(episodes):
                    f, v, tg, geo, pot = kc.extract_state_and_targets(obs[i], r, trackers[r][i])
                    obs_arr[i] = f
                    val_arr[i] = v
                    meta.append((tg, geo, pot))
                ma_list, h1 = p_actor.act_greedy_or_sample(obs_arr, val_arr, h1, temperature=0.15, rngs=rngs[r])
                acts[r] = [kc.execute_macro_action(ma_list[i], obs[i], r, meta[i][0], meta[i][1], meta[i][2], trackers[r][i], rngs[r][i]) for i in range(episodes)]
            else:
                acts[r] = [greedy(obs[i], r, rngs[r][i], partner_spec) for i in range(episodes)]

        next_obs = []
        for i, e in enumerate(envs):
            o, rew, _, _ = e.step(acts[0][i], acts[1][i])
            soups[i] += rew
            next_obs.append(o)
        obs = next_obs

    return tag, float(soups.mean()), float((soups == 0).mean())


def eval_actor_parallel(w_dict, episodes=8, partner_styles=("balanced", "delivery", "patient"),
                        extra_rl_partners=None, temp=0.0, pool=None, label="", verbose=True):
    t0 = time.perf_counter()
    known = load_known_maps()
    transfer = load_transfer_maps()
    partners = {f"greedy_{s}": s for s in partner_styles}
    if extra_rl_partners:
        for pn, pw in extra_rl_partners.items():
            partners[pn] = ("rl", pw)

    tasks = []
    for m in known:
        tasks.append((("self", m["id"], m["family"]), m, w_dict, "self", 0, episodes, 2000, False, temp))
        for pn, ps in partners.items():
            tasks.append((("cross", m["id"], m["family"], pn, 0), m, w_dict, ps, 0, episodes, 3000, True, temp))
            tasks.append((("cross", m["id"], m["family"], pn, 1), m, w_dict, ps, 1, episodes, 4000, True, temp))
    for m in transfer:
        tasks.append((("trans_self", m["id"], m["family"]), m, w_dict, "self", 0, episodes, 5000, False, temp))
        for pn, ps in partners.items():
            tasks.append((("trans_cross", m["id"], m["family"], pn, 0), m, w_dict, ps, 0, episodes, 6000, True, temp))
            tasks.append((("trans_cross", m["id"], m["family"], pn, 1), m, w_dict, ps, 1, episodes, 7000, True, temp))

    if pool is not None:
        results = pool.map(_run_one_cond, tasks)
    else:
        with mp.get_context("spawn").Pool(processes=min(12, len(tasks))) as p:
            results = p.map(_run_one_cond, tasks)

    self_map, cross_raw, tself_map, tcross_raw = {}, {}, {}, {}
    zeros = []
    for tag, mean_s, zr in results:
        zeros.append(zr)
        kind = tag[0]
        if kind == "self":
            self_map[tag[1]] = mean_s
        elif kind == "cross":
            cross_raw.setdefault(tag[1], {}).setdefault(tag[3], []).append(mean_s)
        elif kind == "trans_self":
            tself_map[tag[1]] = mean_s
        elif kind == "trans_cross":
            tcross_raw.setdefault(tag[1], {}).setdefault(tag[3], []).append(mean_s)

    self_fam = {f: [] for f in FAMILIES}
    cross_fam = {f: [] for f in FAMILIES}
    cross_map = {}
    for m in known:
        mid, fam = m["id"], m["family"]
        self_fam[fam].append(self_map[mid])
        p_avgs = [float(np.mean(v)) for v in cross_raw[mid].values()]
        cross_map[mid] = float(np.mean(p_avgs))
        cross_fam[fam].append(cross_map[mid])

    trans_fam = {f: [] for f in FAMILIES}
    trans_map = {}
    for m in transfer:
        mid, fam = m["id"], m["family"]
        p_avgs = [float(np.mean(v)) for v in tcross_raw[mid].values()]
        m_val = 0.5 * tself_map[mid] + 0.5 * float(np.mean(p_avgs))
        trans_map[mid] = (tself_map[mid], float(np.mean(p_avgs)), m_val)
        trans_fam[fam].append(m_val)

    m_self = float(np.mean([np.mean(self_fam[f]) for f in FAMILIES]))
    m_cross = float(np.mean([np.mean(cross_fam[f]) for f in FAMILIES]))
    m_trans = float(np.mean([np.mean(trans_fam[f]) for f in FAMILIES]))
    B = (2.0 * m_self + 3.0 * m_cross + 2.0 * m_trans) / 7.0
    dt = time.perf_counter() - t0

    if verbose:
        print(f"[{label:18s}] B={B:6.3f} | self={m_self:6.3f} cross={m_cross:6.3f} trans={m_trans:6.3f} | zero={np.mean(zeros):.1%} ({dt:.1f}s)", flush=True)
        print("  fam (self/cross/trans):", " | ".join(
            f"{f}:{np.mean(self_fam[f]):.1f}/{np.mean(cross_fam[f]):.1f}/{np.mean(trans_fam[f]):.1f}" for f in FAMILIES
        ), flush=True)
        print("  known maps:", " ".join(f"{m['id']}={self_map[m['id']]:.1f}/{cross_map[m['id']]:.1f}" for m in known), flush=True)
    return dict(B=B, self=m_self, cross=m_cross, transfer=m_trans, self_map=self_map, cross_map=cross_map, trans_map=trans_map)
