"""Test Closed-Loop H=38 Logit-Biased RL Rollout against ALL 3 greedy styles across 10 known maps!"""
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

def _make_bias(pos_acts=(), neg_acts=(), pos_w=2.8, neg_w=-2.2):
    b = np.zeros(kc.NUM_MACRO_ACTIONS, dtype=np.float32)
    for a in pos_acts:
        b[a] = pos_w
    for a in neg_acts:
        b[a] = neg_w
    return b

B_ZERO = np.zeros(kc.NUM_MACRO_ACTIONS, dtype=np.float32)
B_SUPPLIER = _make_bias((kc.ACT_PICK_ONION_PILE, kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_HANDOFF_PLATE), (kc.ACT_SCOOP_POT_A, kc.ACT_SCOOP_POT_B), 3.2, -1.8)
B_DELIVERER = _make_bias((kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT, kc.ACT_SCOOP_POT_A, kc.ACT_SCOOP_POT_B, kc.ACT_DELIVER_SOUP), (), 2.8, 0.0)
B_LOADER = _make_bias((kc.ACT_PICK_ONION_PILE, kc.ACT_PICK_ONION_CNT, kc.ACT_PUT_POT_A, kc.ACT_PUT_POT_B), (kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT), 2.6, -3.0)
B_POT_B = _make_bias((kc.ACT_PUT_POT_B, kc.ACT_SCOOP_POT_B), (), 3.0, 0.0)
B_CACHE = _make_bias((kc.ACT_DROP_CLEAR, kc.ACT_PICK_ONION_CNT), (), 2.6, 0.0)


def eval_closed_loop_cross(m, actor, my_role, style="balanced", seed=3000, horizon=38):
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(seed), swap_starts=(seed % 2 == 1))
    geo = kc.get_map_geo(obs["walls"], obs["objects"])
    gr = np.random.default_rng(seed + 1000)
    tr = kc.EpisodeTracker(my_role)
    h = actor.init_hidden(1)
    ot_role = 1 - my_role

    active_bias = B_ZERO
    active_init_cand = rp.CAND_PURE_RL
    init_inv_at_plan = -1
    steps_since = 99
    prev_psig = None
    tot = 0.0

    for t in range(400):
        f, v, tg, _, pot = kc.extract_state_and_targets(obs, my_role, tr, geo=geo)
        lg, h = actor.step(f[None, :], v[None, :], h)
        my_inv = int(obs["players"][my_role]["inventory"])
        timers = obs["pot_timers"]
        psig = tuple(0 if int(timers[y, x]) == 0 else (1 if int(timers[y, x]) <= 20 else (2 if int(timers[y, x]) < 23 else 3)) for x, y in geo.pots)
        steps_since += 1

        need_plan = (prev_psig is None or my_inv != init_inv_at_plan or psig != prev_psig or steps_since >= 12)
        if need_plan:
            steps_since = 0
            init_inv_at_plan = my_inv
            prev_psig = psig
            sim0 = rp.MicroSim(obs, geo)
            det_cands = rp._select_cross_candidates(obs, my_role, my_inv, v, lg[0], geo)
            # Build closed-loop candidate list: (init_cand, bias_vec, prior_pen)
            specs = [(rp.CAND_PURE_RL, B_ZERO, 0.0)]
            rl_top1 = int(np.argmax(lg[0]))
            for c in det_cands:
                if c != rl_top1:
                    specs.append((c, B_ZERO, 0.15))
            # Add coherent multi-step Logit-Biased RL role modes!
            um = geo.cell_to_id[tuple(obs["players"][my_role]["position"])]
            uo = geo.cell_to_id[tuple(obs["players"][ot_role]["position"])]
            same_c = (int(geo.comp[um]) == int(geo.comp[uo]))
            if (same_c and len(geo.bridge_counters) > 0) or (not same_c and int(geo.d_P[um]) >= kc.INF):
                specs.append((rp.CAND_PURE_RL, B_SUPPLIER, 0.15))
            specs.append((rp.CAND_PURE_RL, B_DELIVERER, 0.15))
            specs.append((rp.CAND_PURE_RL, B_LOADER, 0.15))
            if len(geo.pots) >= 2:
                specs.append((rp.CAND_PURE_RL, B_POT_B, 0.15))
            else:
                specs.append((rp.CAND_PURE_RL, B_CACHE, 0.15))

            M = len(specs)
            sims = [sim0.clone() for _ in range(M)]
            trs = [rp._clone_tracker(tr) for _ in range(M)]
            hs = np.repeat(h, M, axis=0)
            still = [True] * M
            lim = [22 if s[0] >= 101 else 10 for s in specs]
            cache = [None] * M
            prev_inv_m = [my_inv] * M
            prev_pos_m = [tuple(sim0.pos[my_role])] * M
            prev_ps_m = [sim0.pots_sig() for _ in range(M)]
            scores = np.zeros(M, dtype=np.float64)
            disc = 1.0
            gamma = 0.992
            H = min(horizon, sim0.rem)

            for k in range(H):
                cur_obs = [s.get_obs() for s in sims]
                ev_i, ev_o, ev_v, ev_h, ev_m = [], [], [], [], []
                for m_i in range(M):
                    s = sims[m_i]
                    ps_c = s.pots_sig()
                    pc = (ps_c != prev_ps_m[m_i])
                    prev_ps_m[m_i] = ps_c
                    pmc = (s.pos[my_role][0], s.pos[my_role][1])
                    if specs[m_i][0] < 100 and k > 0 and s.inv[my_role] != my_inv:
                        still[m_i] = False
                    if k >= lim[m_i]:
                        still[m_i] = False
                    nm = (cache[m_i] is None or s.inv[my_role] != prev_inv_m[m_i] or pmc == prev_pos_m[m_i] or pc or (k % 3 == 0))
                    prev_inv_m[m_i] = s.inv[my_role]
                    prev_pos_m[m_i] = pmc
                    if nm:
                        ff, vv, tt, _, pp = kc.extract_state_and_targets(cur_obs[m_i], my_role, trs[m_i], geo=geo)
                        ev_i.append(m_i); ev_o.append(ff); ev_v.append(vv); ev_h.append(hs[m_i]); ev_m.append((tt, pp, vv))
                if ev_i:
                    lgs_b, nhs = actor.step(np.asarray(ev_o, dtype=np.float32), np.asarray(ev_v, dtype=np.bool_), np.asarray(ev_h, dtype=np.float32))
                    for j, m_i in enumerate(ev_i):
                        hs[m_i] = nhs[j]
                        c_id, b_vec, _ = specs[m_i]
                        tt, pp, vv = ev_m[j]
                        lg_adj = np.where(vv, lgs_b[j] + b_vec, -1e9)
                        rma = int(np.argmax(lg_adj))
                        ma = rp._resolve_cand(c_id, sims[m_i].inv[my_role], vv, rma) if still[m_i] else rma
                        cache[m_i] = (ma, tt, pp)
                for m_i in range(M):
                    ma, tt, pp = cache[m_i]
                    a_m = kc.execute_macro_action(ma, cur_obs[m_i], my_role, tt, geo, pp, trs[m_i], None)
                    a_o = rp._fast_greedy_action(cur_obs[m_i], ot_role, geo)
                    a0, a1 = (a_m, a_o) if my_role == 0 else (a_o, a_m)
                    sp = sims[m_i].step(a0, a1)
                    if sp > 0.0:
                        scores[m_i] += disc * 20.0 * sp
                disc *= gamma
            for m_i in range(M):
                scores[m_i] += disc * rp._terminal_potential(sims[m_i]) - specs[m_i][2]
            bm = int(np.argmax(scores))
            active_init_cand, active_bias, _ = specs[bm]

        # Closed-loop execution using LIVE obs & LIVE actor logits + active_bias!
        lg_live = np.where(v, lg[0] + active_bias, -1e9)
        rma_live = int(np.argmax(lg_live))
        ma_live = rp._resolve_cand(active_init_cand, my_inv, v, rma_live) if steps_since <= 10 else rma_live
        a_me = kc.execute_macro_action(ma_live, obs, my_role, tg, geo, pot, tr, None)
        a_ot = greedy(obs, ot_role, gr, style)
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
        rs = [eval_closed_loop_cross(m, actor, r, style=st, seed=3000 + i)
              for st in ("balanced", "delivery", "patient") for r in (0, 1) for i in range(2)]
        dt = (time.perf_counter() - t0) / len(rs)
        fam_scores.setdefault(m["family"], []).append(float(np.mean(rs)))
        print(f"  {m['id']:18s}: mean={np.mean(rs):5.2f} (bal={np.mean(rs[:4]):4.1f} del={np.mean(rs[4:8]):4.1f} pat={np.mean(rs[8:]):4.1f}) | 1ep={dt:.2f}s (est16={16*dt:.1f}s)", flush=True)

    fam_mean = float(np.mean([np.mean(v) for v in fam_scores.values()]))
    print(f"\nCLOSED-LOOP LOGIT-BIAS CROSS (3 greedy) MEAN = {fam_mean:.3f}  " +
          " | ".join(f"{k}:{np.mean(v):.2f}" for k, v in fam_scores.items()))
