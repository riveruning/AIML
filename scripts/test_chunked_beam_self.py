"""Test Batched Chunked RL-Guided Beam Search (50-step chunks, M=16 samples, 3-step cached)
across all 10 known maps! 100% pure NumPy, map-agnostic, genuine RL policy guided!
"""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
import rl_rollout_planner as rp


def plan_chunk_batched(sim0, geo, actors, tr0_in, tr1_in, h0s_in, h1s_in,
                       chunk_len=50, lookahead=64, n_samples=16, seed=12345):
    """Run M batched RL-guided rollouts for `lookahead` steps, return best `chunk_len` action pairs!"""
    rng = np.random.default_rng(seed)
    n_act = len(actors)
    # Build M candidates: 1 deterministic greedy per actor + stochastic T-samples from actors
    # Group by actor_idx so each actor does ONE batched step per time step!
    specs = []
    for ai in range(n_act):
        specs.append((ai, 0.0))
    temps = [0.22, 0.32, 0.45, 0.62, 0.80]
    while len(specs) < n_samples:
        idx = len(specs) - n_act
        ai = idx % n_act
        temp = temps[idx % len(temps)]
        specs.append((ai, temp))
    M = len(specs)

    sims = [sim0.clone() for _ in range(M)]
    trs0 = [rp._clone_tracker(tr0_in) for _ in range(M)]
    trs1 = [rp._clone_tracker(tr1_in) for _ in range(M)]
    hs0 = [h0s_in[ai].copy() for ai, _ in specs]
    hs1 = [h1s_in[ai].copy() for ai, _ in specs]

    cache0 = [None] * M
    cache1 = [None] * M
    prev_inv = [[sim0.inv[0], sim0.inv[1]] for _ in range(M)]
    prev_pos = [[(sim0.pos[0][0], sim0.pos[0][1]), (sim0.pos[1][0], sim0.pos[1][1])] for _ in range(M)]
    prev_psig = [sim0.pots_sig() for _ in range(M)]

    rec_acts = [[] for _ in range(M)]
    scores = np.zeros(M, dtype=np.float64)
    soups_tot = np.zeros(M, dtype=np.float64)
    disc = 1.0
    gamma = 0.994

    H = min(lookahead, sim0.rem)
    for k in range(H):
        cur_obs = [s.get_obs() for s in sims]
        # Group evaluations by actor_idx
        by_actor = [[] for _ in range(n_act)]
        for m in range(M):
            s = sims[m]
            psig = s.pots_sig()
            psig_chg = (psig != prev_psig[m])
            prev_psig[m] = psig
            p0c = (s.pos[0][0], s.pos[0][1])
            p1c = (s.pos[1][0], s.pos[1][1])
            need0 = (cache0[m] is None or s.inv[0] != prev_inv[m][0] or p0c == prev_pos[m][0] or psig_chg or (k % 3 == 0))
            need1 = (cache1[m] is None or s.inv[1] != prev_inv[m][1] or p1c == prev_pos[m][1] or psig_chg or (k % 3 == 0))
            prev_inv[m][0], prev_inv[m][1] = s.inv[0], s.inv[1]
            prev_pos[m][0], prev_pos[m][1] = p0c, p1c
            ai, temp = specs[m]
            if need0:
                f, vv, tg, _, pot = kc.extract_state_and_targets(cur_obs[m], 0, trs0[m], geo=geo)
                by_actor[ai].append((m, 0, temp, f, vv, hs0[m][0], tg, pot))
            if need1:
                f, vv, tg, _, pot = kc.extract_state_and_targets(cur_obs[m], 1, trs1[m], geo=geo)
                by_actor[ai].append((m, 1, temp, f, vv, hs1[m][0], tg, pot))

        for ai, batch in enumerate(by_actor):
            if not batch:
                continue
            obs_b = np.asarray([x[3] for x in batch], dtype=np.float32)
            val_b = np.asarray([x[4] for x in batch], dtype=np.bool_)
            h_b = np.asarray([x[5] for x in batch], dtype=np.float32)
            lgs, new_hs = actors[ai].step(obs_b, val_b, h_b)
            for j, (m, r_id, temp, _, vv, _, tg, pot) in enumerate(batch):
                if temp <= 1e-6:
                    ma = int(np.argmax(lgs[j]))
                else:
                    lg = (lgs[j] / temp).astype(np.float64)
                    lg -= np.max(lg)
                    p = np.where(vv, np.exp(lg), 0.0)
                    ps = p.sum()
                    p = p / ps if ps > 0 else vv.astype(np.float64) / max(vv.sum(), 1)
                    ma = int(rng.choice(kc.NUM_MACRO_ACTIONS, p=p))
                if r_id == 0:
                    hs0[m] = new_hs[j:j + 1]
                    cache0[m] = (ma, tg, pot)
                else:
                    hs1[m] = new_hs[j:j + 1]
                    cache1[m] = (ma, tg, pot)

        for m in range(M):
            ma0, tg0, pot0 = cache0[m]
            ma1, tg1, pot1 = cache1[m]
            a0 = kc.execute_macro_action(ma0, cur_obs[m], 0, tg0, geo, pot0, trs0[m], None)
            a1 = kc.execute_macro_action(ma1, cur_obs[m], 1, tg1, geo, pot1, trs1[m], None)
            sp = sims[m].step(a0, a1)
            if sp > 0.0:
                scores[m] += disc * 20.0 * sp
                soups_tot[m] += sp
            if k < chunk_len:
                rec_acts[m].append((a0, a1))
        disc *= gamma

    for m in range(M):
        scores[m] += disc * rp._terminal_potential(sims[m])

    best_m = int(np.argmax(scores))
    return rec_acts[best_m]


if __name__ == "__main__":
    maps = json.loads((ROOT / "public-maps.json").read_text())
    paths = [
        "runs/v3_full_s42/best_weights.npz",
        "runs/v4_self_spec/best_weights.npz",
        "runs/v4_cross_spec/ckpt_u200.npz",
    ]
    actors = []
    for p in paths:
        with np.load(ROOT / p, allow_pickle=False) as w:
            actors.append(NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files}))

    fam_scores = {}
    for m in maps:
        s_list = []
        t0 = time.perf_counter()
        for sw in (False, True):
            env = FastOvercookedEnv(m)
            obs = env.reset(np.random.default_rng(1000), swap_starts=sw)
            geo = kc.get_map_geo(obs["walls"], obs["objects"])
            tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
            h0s = [a.init_hidden(1) for a in actors]
            h1s = [a.init_hidden(1) for a in actors]
            plan = []
            p_idx = 0
            tot = 0.0
            for t in range(400):
                if p_idx >= len(plan):
                    sim_now = rp.MicroSim(obs, geo)
                    plan = plan_chunk_batched(sim_now, geo, actors, tr0, tr1, h0s, h1s,
                                              chunk_len=40, lookahead=64, n_samples=20, seed=10000 + t)
                    p_idx = 0
                a0, a1 = plan[p_idx]
                p_idx += 1
                # Keep trackers & hidden states updated along executed trajectory!
                f0, v0, _, _, _ = kc.extract_state_and_targets(obs, 0, tr0, geo=geo)
                f1, v1, _, _, _ = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
                for ai, act in enumerate(actors):
                    _, hs = act.step(np.stack([f0, f1]), np.stack([v0, v1]), np.concatenate([h0s[ai], h1s[ai]]))
                    h0s[ai], h1s[ai] = hs[0:1], hs[1:2]
                tr0.last_my_action = a0
                tr1.last_my_action = a1
                obs, r, _, _ = env.step(a0, a1)
                tot += r
            s_list.append(tot)
        dt = (time.perf_counter() - t0) / 2.0
        fam_scores.setdefault(m["family"], []).append(float(np.mean(s_list)))
        print(f"  {m['id']:18s}: sw0={s_list[0]:4.1f} sw1={s_list[1]:4.1f} mean={np.mean(s_list):5.2f} | 1ep={dt:.2f}s", flush=True)

    fam_mean = float(np.mean([np.mean(v) for v in fam_scores.values()]))
    print(f"\nCHUNKED RL-BEAM SELF-PLAY MEAN = {fam_mean:.3f}  " +
          " | ".join(f"{k}:{np.mean(v):.2f}" for k, v in fam_scores.items()))
