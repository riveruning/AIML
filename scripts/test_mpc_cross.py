"""Test Batched H=42 Stochastic RL-MPC Rollout against greedy_balanced across all 10 known maps!"""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
from policy_lib import greedy
import rl_rollout_planner as rp


def mpc_cross_episode(m, actor, my_role, seed=3000, horizon=42, n_samples=16):
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(seed), swap_starts=(seed % 2 == 1))
    geo = kc.get_map_geo(obs["walls"], obs["objects"])
    gr = np.random.default_rng(seed + 1000)
    tr = kc.EpisodeTracker(my_role)
    h = actor.init_hidden(1)
    ot_role = 1 - my_role

    plan_acts = []
    plan_ot_pos = []
    p_idx = 0
    tot = 0.0
    rng_plan = np.random.default_rng(77777)

    for t in range(400):
        f, v, tg, _, pot = kc.extract_state_and_targets(obs, my_role, tr, geo=geo)
        lg, h = actor.step(f[None, :], v[None, :], h)
        # Replan if plan exhausted OR greedy deviated from predicted position!
        need_replan = (p_idx >= len(plan_acts)) or (tuple(obs["players"][ot_role]["position"]) != plan_ot_pos[p_idx])
        if need_replan:
            sim0 = rp.MicroSim(obs, geo)
            my_inv = int(obs["players"][my_role]["inventory"])
            det_cands = rp._select_cross_candidates(obs, my_role, my_inv, v, lg[0], geo)
            # Mix deterministic macro branches + RL stochastic multi-step samples!
            specs = [(c, 0.0, 0.0) for c in det_cands]
            temps = [0.30, 0.45, 0.65, 0.90, 1.25]
            while len(specs) < n_samples:
                tp = temps[(len(specs) - len(det_cands)) % len(temps)]
                ep = 0.08 if tp >= 0.90 else 0.0
                specs.append((rp.CAND_PURE_RL, tp, ep))
            M = len(specs)
            sims = [sim0.clone() for _ in range(M)]
            trs = [rp._clone_tracker(tr) for _ in range(M)]
            hs = np.repeat(h, M, axis=0)
            still = [True] * M
            lim = [22 if s[0] >= 100 else 10 for s in specs]
            cache = [None] * M
            prev_inv = [my_inv] * M
            prev_pos = [tuple(sim0.pos[my_role])] * M
            prev_psig = [sim0.pots_sig() for _ in range(M)]
            rec_a = [[] for _ in range(M)]
            rec_op = [[] for _ in range(M)]
            scores = np.zeros(M, dtype=np.float64)
            disc = 1.0
            gamma = 0.992
            H = min(horizon, sim0.rem)

            for k in range(H):
                cur_obs = [s.get_obs() for s in sims]
                ev_i, ev_o, ev_v, ev_h, ev_m = [], [], [], [], []
                for m_i in range(M):
                    s = sims[m_i]
                    psig = s.pots_sig()
                    pc = (psig != prev_psig[m_i])
                    prev_psig[m_i] = psig
                    pmc = (s.pos[my_role][0], s.pos[my_role][1])
                    if specs[m_i][0] < 100 and k > 0 and s.inv[my_role] != my_inv:
                        still[m_i] = False
                    if k >= lim[m_i]:
                        still[m_i] = False
                    nm = (cache[m_i] is None or s.inv[my_role] != prev_inv[m_i] or pmc == prev_pos[m_i] or pc or (k % 3 == 0))
                    prev_inv[m_i] = s.inv[my_role]
                    prev_pos[m_i] = pmc
                    if nm:
                        ff, vv, tt, _, pp = kc.extract_state_and_targets(cur_obs[m_i], my_role, trs[m_i], geo=geo)
                        ev_i.append(m_i); ev_o.append(ff); ev_v.append(vv); ev_h.append(hs[m_i]); ev_m.append((tt, pp, vv))
                if ev_i:
                    lgs_b, nhs = actor.step(np.asarray(ev_o, dtype=np.float32), np.asarray(ev_v, dtype=np.bool_), np.asarray(ev_h, dtype=np.float32))
                    for j, m_i in enumerate(ev_i):
                        hs[m_i] = nhs[j]
                        c_id, temp, eps = specs[m_i]
                        tt, pp, vv = ev_m[j]
                        if temp <= 1e-6:
                            rma = int(np.argmax(lgs_b[j]))
                        elif eps > 0.0 and rng_plan.random() < eps:
                            v_ids = np.flatnonzero(vv)
                            rma = int(rng_plan.choice(v_ids)) if len(v_ids) else 15
                        else:
                            l64 = (lgs_b[j] / temp).astype(np.float64); l64 -= np.max(l64)
                            pr = np.where(vv, np.exp(l64), 0.0); ps_ = pr.sum()
                            pr = pr / ps_ if ps_ > 0 else vv.astype(np.float64) / max(vv.sum(), 1)
                            rma = int(rng_plan.choice(kc.NUM_MACRO_ACTIONS, p=pr))
                        ma = rp._resolve_cand(c_id, sims[m_i].inv[my_role], vv, rma) if still[m_i] else rma
                        cache[m_i] = (ma, tt, pp)
                for m_i in range(M):
                    ma, tt, pp = cache[m_i]
                    a_m = kc.execute_macro_action(ma, cur_obs[m_i], my_role, tt, geo, pp, trs[m_i], None)
                    a_o = rp._fast_greedy_action(cur_obs[m_i], ot_role, geo)
                    if k < 14:
                        rec_a[m_i].append(a_m)
                        rec_op[m_i].append((sims[m_i].pos[ot_role][0], sims[m_i].pos[ot_role][1]))
                    a0, a1 = (a_m, a_o) if my_role == 0 else (a_o, a_m)
                    sp = sims[m_i].step(a0, a1)
                    if sp > 0.0:
                        scores[m_i] += disc * 20.0 * sp
                disc *= gamma
            for m_i in range(M):
                scores[m_i] += disc * rp._terminal_potential(sims[m_i])
            bm = int(np.argmax(scores))
            plan_acts = rec_a[bm]
            plan_ot_pos = rec_op[bm]
            p_idx = 0

        a_me = plan_acts[p_idx]
        p_idx += 1
        tr.last_my_action = a_me
        a_ot = greedy(obs, ot_role, gr, "balanced")
        a0, a1 = (a_me, a_ot) if my_role == 0 else (a_ot, a_me)
        obs, r, _, _ = env.step(a0, a1)
        tot += r
    return tot


if __name__ == "__main__":
    maps = json.loads((ROOT / "public-maps.json").read_text())
    with np.load(ROOT / "runs/v4_cross_spec/ckpt_u200.npz", allow_pickle=False) as w:
        actor = NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files})

    fam_scores = {}
    for m in maps:
        t0 = time.perf_counter()
        rs = [mpc_cross_episode(m, actor, r, seed=3000 + i) for r in (0, 1) for i in range(2)]
        dt = (time.perf_counter() - t0) / 4.0
        fam_scores.setdefault(m["family"], []).append(float(np.mean(rs)))
        print(f"  {m['id']:18s}: r0={np.mean(rs[:2]):5.2f} r1={np.mean(rs[2:]):5.2f} mean={np.mean(rs):5.2f} | 1ep={dt:.2f}s (est16={16*dt:.1f}s)", flush=True)

    fam_mean = float(np.mean([np.mean(v) for v in fam_scores.values()]))
    print(f"\nSTOCHASTIC RL-MPC CROSS (greedy_balanced) MEAN = {fam_mean:.3f}  " +
          " | ".join(f"{k}:{np.mean(v):.2f}" for k, v in fam_scores.items()))
