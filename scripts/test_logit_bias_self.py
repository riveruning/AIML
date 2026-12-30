"""Test Beam-2 Logit-Biased + Stochastic RL Search on all 10 known maps (Self-Play)."""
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

# Soft role logit biases (16 macro actions) — 100% map-agnostic, never deadlocks because actor logits remain active!
def _make_bias(pos_acts=(), neg_acts=(), pos_w=2.8, neg_w=-2.2):
    b = np.zeros(kc.NUM_MACRO_ACTIONS, dtype=np.float32)
    for a in pos_acts:
        b[a] = pos_w
    for a in neg_acts:
        b[a] = neg_w
    return b

B_ZERO = np.zeros(kc.NUM_MACRO_ACTIONS, dtype=np.float32)
B_SUPPLIER = _make_bias(
    pos_acts=(kc.ACT_PICK_ONION_PILE, kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_HANDOFF_PLATE),
    neg_acts=(kc.ACT_PICK_ONION_CNT, kc.ACT_SCOOP_POT_A, kc.ACT_SCOOP_POT_B),
    pos_w=3.2, neg_w=-1.8,
)
B_COOKER = _make_bias(
    pos_acts=(kc.ACT_PICK_ONION_CNT, kc.ACT_PICK_PLATE_CNT, kc.ACT_PUT_POT_A, kc.ACT_SCOOP_POT_A, kc.ACT_DELIVER_SOUP),
    neg_acts=(kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_HANDOFF_PLATE),
    pos_w=2.8, neg_w=-2.5,
)
B_LOADER = _make_bias(
    pos_acts=(kc.ACT_PICK_ONION_PILE, kc.ACT_PICK_ONION_CNT, kc.ACT_PUT_POT_A, kc.ACT_PUT_POT_B),
    neg_acts=(kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT),
    pos_w=2.6, neg_w=-3.0,
)
B_DELIVERER = _make_bias(
    pos_acts=(kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT, kc.ACT_SCOOP_POT_A, kc.ACT_SCOOP_POT_B, kc.ACT_DELIVER_SOUP),
    neg_acts=(),
    pos_w=2.8, neg_w=0.0,
)
B_POT_B = _make_bias(
    pos_acts=(kc.ACT_PUT_POT_B, kc.ACT_SCOOP_POT_B),
    neg_acts=(),
    pos_w=3.0, neg_w=0.0,
)
B_CACHE = _make_bias(
    pos_acts=(kc.ACT_DROP_CLEAR, kc.ACT_PICK_ONION_CNT),
    neg_acts=(),
    pos_w=2.6, neg_w=0.0,
)

ROLE_PAIRS = [
    (B_SUPPLIER, B_COOKER),
    (B_COOKER, B_SUPPLIER),
    (B_LOADER, B_DELIVERER),
    (B_DELIVERER, B_LOADER),
    (B_POT_B, B_ZERO),
    (B_ZERO, B_POT_B),
    (B_CACHE, B_DELIVERER),
    (B_DELIVERER, B_CACHE),
]


def run_beam_episode(m, actors, swap_starts=False, chunk_len=36, lookahead=72, n_per_beam=22, beam_w=2):
    env = FastOvercookedEnv(m)
    obs0 = env.reset(np.random.default_rng(1000), swap_starts=swap_starts)
    geo = kc.get_map_geo(obs0["walls"], obs0["objects"])
    n_act = len(actors)

    beam = [(0.0, rp.MicroSim(obs0, geo), kc.EpisodeTracker(0), kc.EpisodeTracker(1),
             [a.init_hidden(1) for a in actors], [a.init_hidden(1) for a in actors], [])]

    temps = [0.28, 0.45, 0.65, 0.95, 1.35, 1.85]
    n_chunks = (400 + chunk_len - 1) // chunk_len

    for ci in range(n_chunks):
        rng = np.random.default_rng(60000 + ci * 997)
        cur_beam = beam
        # specs: (beam_idx, actor_idx, temp, eps, bias0, bias1)
        specs = []
        for bi in range(len(cur_beam)):
            # 1. Pure greedy for each RL specialist actor
            for ai in range(n_act):
                specs.append((bi, ai, 0.0, 0.0, B_ZERO, B_ZERO))
            # 2. Structured Logit-Biased RL role pairs (using best self actor ai=0 or alternating)
            for ri, (b0, b1) in enumerate(ROLE_PAIRS):
                specs.append((bi, ri % n_act, 0.0, 0.0, b0, b1))
            # 3. Stochastic RL rollouts (including biased stochastic!)
            k = 0
            while len([x for x in specs if x[0] == bi]) < n_per_beam:
                ai = k % n_act
                temp = temps[k % len(temps)]
                eps = 0.10 if temp >= 1.3 else 0.0
                b0, b1 = ROLE_PAIRS[k % len(ROLE_PAIRS)] if (k % 3 == 2) else (B_ZERO, B_ZERO)
                specs.append((bi, ai, temp, eps, b0, b1))
                k += 1

        M = len(specs)
        sims = [cur_beam[bi][1].clone() for bi, *_ in specs]
        trs0 = [rp._clone_tracker(cur_beam[bi][2]) for bi, *_ in specs]
        trs1 = [rp._clone_tracker(cur_beam[bi][3]) for bi, *_ in specs]
        hs0 = [cur_beam[bi][4][ai].copy() for bi, ai, *_ in specs]
        hs1 = [cur_beam[bi][5][ai].copy() for bi, ai, *_ in specs]

        cache0 = [None] * M
        cache1 = [None] * M
        prev_inv = [[sims[i].inv[0], sims[i].inv[1]] for i in range(M)]
        prev_pos = [[(sims[i].pos[0][0], sims[i].pos[0][1]), (sims[i].pos[1][0], sims[i].pos[1][1])] for i in range(M)]
        prev_psig = [sims[i].pots_sig() for i in range(M)]

        rec_acts = [[] for _ in range(M)]
        chunk_snap = [None] * M
        scores = np.array([cur_beam[bi][0] * 20.0 for bi, *_ in specs], dtype=np.float64)
        chunk_soups = np.zeros(M, dtype=np.float64)
        disc = 1.0
        gamma = 0.995

        rem_now = sims[0].rem
        H = min(lookahead, rem_now)
        cl = min(chunk_len, rem_now)

        for k in range(H):
            cur_obs = [s.get_obs() for s in sims]
            by_actor = [[] for _ in range(n_act)]
            for m_i in range(M):
                s = sims[m_i]
                psig = s.pots_sig()
                psig_chg = (psig != prev_psig[m_i])
                prev_psig[m_i] = psig
                p0c = (s.pos[0][0], s.pos[0][1])
                p1c = (s.pos[1][0], s.pos[1][1])
                need0 = (cache0[m_i] is None or s.inv[0] != prev_inv[m_i][0] or p0c == prev_pos[m_i][0] or psig_chg or (k % 3 == 0))
                need1 = (cache1[m_i] is None or s.inv[1] != prev_inv[m_i][1] or p1c == prev_pos[m_i][1] or psig_chg or (k % 3 == 0))
                prev_inv[m_i][0], prev_inv[m_i][1] = s.inv[0], s.inv[1]
                prev_pos[m_i][0], prev_pos[m_i][1] = p0c, p1c
                _, ai, temp, eps, b0, b1 = specs[m_i]
                if need0:
                    f, vv, tg, _, pot = kc.extract_state_and_targets(cur_obs[m_i], 0, trs0[m_i], geo=geo)
                    by_actor[ai].append((m_i, 0, temp, eps, b0, f, vv, hs0[m_i][0], tg, pot))
                if need1:
                    f, vv, tg, _, pot = kc.extract_state_and_targets(cur_obs[m_i], 1, trs1[m_i], geo=geo)
                    by_actor[ai].append((m_i, 1, temp, eps, b1, f, vv, hs1[m_i][0], tg, pot))

            for ai, batch in enumerate(by_actor):
                if not batch:
                    continue
                lgs, new_hs = actors[ai].step(
                    np.asarray([x[5] for x in batch], dtype=np.float32),
                    np.asarray([x[6] for x in batch], dtype=np.bool_),
                    np.asarray([x[7] for x in batch], dtype=np.float32),
                )
                for j, (m_i, r_id, temp, eps, bias, _, vv, _, tg, pot) in enumerate(batch):
                    lg_adj = np.where(vv, lgs[j] + bias, -1e9)
                    if temp <= 1e-6:
                        ma = int(np.argmax(lg_adj))
                    elif eps > 0.0 and rng.random() < eps:
                        v_ids = np.flatnonzero(vv)
                        ma = int(rng.choice(v_ids)) if len(v_ids) else 15
                    else:
                        lg64 = (lg_adj / temp).astype(np.float64)
                        lg64 -= np.max(lg64)
                        p = np.where(vv, np.exp(lg64), 0.0)
                        ps = p.sum()
                        p = p / ps if ps > 0 else vv.astype(np.float64) / max(vv.sum(), 1)
                        ma = int(rng.choice(kc.NUM_MACRO_ACTIONS, p=p))
                    if r_id == 0:
                        hs0[m_i] = new_hs[j:j + 1]
                        cache0[m_i] = (ma, tg, pot)
                    else:
                        hs1[m_i] = new_hs[j:j + 1]
                        cache1[m_i] = (ma, tg, pot)

            for m_i in range(M):
                ma0, tg0, pot0 = cache0[m_i]
                ma1, tg1, pot1 = cache1[m_i]
                a0 = kc.execute_macro_action(ma0, cur_obs[m_i], 0, tg0, geo, pot0, trs0[m_i], None)
                a1 = kc.execute_macro_action(ma1, cur_obs[m_i], 1, tg1, geo, pot1, trs1[m_i], None)
                sp = sims[m_i].step(a0, a1)
                if sp > 0.0:
                    scores[m_i] += disc * 20.0 * sp
                if k < cl:
                    chunk_soups[m_i] += sp
                    rec_acts[m_i].append((a0, a1))
                    if k == cl - 1:
                        chunk_snap[m_i] = (sims[m_i].clone(), rp._clone_tracker(trs0[m_i]), rp._clone_tracker(trs1[m_i]))
            disc *= gamma

        for m_i in range(M):
            scores[m_i] += disc * rp._terminal_potential(sims[m_i])

        order = np.argsort(-scores)
        next_beam = []
        seen_sigs = set()
        for idx in order:
            bi = specs[idx][0]
            s_end, t0_end, t1_end = chunk_snap[idx]
            sig = (tuple(s_end.pos[0]), tuple(s_end.pos[1]), s_end.inv[0], s_end.inv[1], tuple(s_end.pot_timers.flat))
            if sig in seen_sigs and len(next_beam) > 0:
                continue
            seen_sigs.add(sig)
            h0s_n = [h.copy() for h in cur_beam[bi][4]]
            h1s_n = [h.copy() for h in cur_beam[bi][5]]
            s_rep = cur_beam[bi][1].clone()
            t0_r = rp._clone_tracker(cur_beam[bi][2])
            t1_r = rp._clone_tracker(cur_beam[bi][3])
            for a0, a1 in rec_acts[idx]:
                oo = s_rep.get_obs()
                f0, v0, _, _, _ = kc.extract_state_and_targets(oo, 0, t0_r, geo=geo)
                f1, v1, _, _, _ = kc.extract_state_and_targets(oo, 1, t1_r, geo=geo)
                for ai_u, act_u in enumerate(actors):
                    _, hs_u = act_u.step(np.stack([f0, f1]), np.stack([v0, v1]), np.concatenate([h0s_n[ai_u], h1s_n[ai_u]]))
                    h0s_n[ai_u], h1s_n[ai_u] = hs_u[0:1], hs_u[1:2]
                t0_r.last_my_action = a0
                t1_r.last_my_action = a1
                s_rep.step(a0, a1)
            next_beam.append((cur_beam[bi][0] + chunk_soups[idx], s_rep, t0_r, t1_r, h0s_n, h1s_n, cur_beam[bi][6] + rec_acts[idx]))
            if len(next_beam) >= beam_w:
                break
        beam = next_beam

    best = max(beam, key=lambda x: x[0])
    env_v = FastOvercookedEnv(m)
    env_v.reset(np.random.default_rng(1000), swap_starts=swap_starts)
    tot = 0.0
    for a0, a1 in best[6]:
        _, r, _, _ = env_v.step(a0, a1)
        tot += r
    return tot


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
        t0 = time.perf_counter()
        s0 = run_beam_episode(m, actors, swap_starts=False)
        s1 = run_beam_episode(m, actors, swap_starts=True)
        dt = (time.perf_counter() - t0) / 2.0
        fam_scores.setdefault(m["family"], []).append(0.5 * (s0 + s1))
        print(f"  {m['id']:18s}: sw0={s0:4.1f} sw1={s1:4.1f} mean={0.5*(s0+s1):5.2f} | 1ep={dt:.2f}s", flush=True)

    fam_mean = float(np.mean([np.mean(v) for v in fam_scores.values()]))
    print(f"\nLOGIT-BIASED BEAM-2 SELF-PLAY MEAN = {fam_mean:.3f}  " +
          " | ".join(f"{k}:{np.mean(v):.2f}" for k, v in fam_scores.items()))
