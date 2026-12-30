"""Test conditional bridge-plate (+10) & bridge-onion (+10) RL biases on the 5 headroom maps!"""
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

# Dynamic conditional role modes (never deadlock because invalid actions are masked to -1e9!)
MODE_NONE = 0
MODE_BRIDGE_PLATER = 1   # When pot active & no bridge plate -> strongly prefer picking plate + dropping on bridge!
MODE_BRIDGE_ONION = 2    # When sh_o < 3 -> strongly prefer picking onion + dropping on bridge!
MODE_BRIDGE_BOTH = 3     # Feed plates when pot active & sh_b==0, else feed onions up to sh_o<3!
MODE_COOKER_STAY = 4     # Strongly prefer bridge onions/plates + putting/scooping/delivering!
MODE_DELIVERER = 5       # Strongly prefer timely plate + scoop + deliver!
MODE_LOADER = 6          # Strongly prefer onion -> pot, avoid plates!
MODE_POT_B = 7           # Strongly prefer PUT_POT_B / SCOOP_POT_B!


def apply_cond_mode(logits, valid, mode, obs, role, geo):
    if mode == MODE_NONE:
        return np.where(valid, logits, -1e9)
    adj = logits.copy()
    me = obs["players"][role]
    ot = obs["players"][1 - role]
    inv = int(me["inventory"])
    ot_inv = int(ot["inventory"])
    timers = obs["pot_timers"]
    objs = obs["objects"]
    um = geo.cell_to_id[tuple(me["position"])]
    uo = geo.cell_to_id[tuple(ot["position"])]
    same_c = (int(geo.comp[um]) == int(geo.comp[uo]))
    key_cnts = geo.bridge_counters if same_c else geo.shared_counters
    sh_o = sum(1 for c in key_cnts if int(objs[c[1], c[0]]) == 3)
    sh_b = sum(1 for c in key_cnts if int(objs[c[1], c[0]]) == 5)
    n_cook = sum(1 for x, y in geo.pots if int(timers[y, x]) <= 20)
    min_ac = min((int(timers[y, x]) for x, y in geo.pots if int(timers[y, x]) <= 20), default=99)

    if mode in (MODE_BRIDGE_PLATER, MODE_BRIDGE_BOTH):
        if inv == 5 and valid[kc.ACT_DROP_HANDOFF_PLATE]:
            adj[kc.ACT_DROP_HANDOFF_PLATE] += 10.0
        elif inv == 1 and n_cook > 0 and sh_b == 0 and ot_inv != 5 and valid[kc.ACT_PICK_PLATE_PILE]:
            adj[kc.ACT_PICK_PLATE_PILE] += 8.0
    if mode in (MODE_BRIDGE_ONION, MODE_BRIDGE_BOTH):
        if inv == 3 and valid[kc.ACT_DROP_HANDOFF_POT] and sh_o < 3:
            adj[kc.ACT_DROP_HANDOFF_POT] += 10.0
        elif inv == 1 and sh_o < 3 and valid[kc.ACT_PICK_ONION_PILE]:
            if not (mode == MODE_BRIDGE_BOTH and n_cook > 0 and sh_b == 0 and ot_inv != 5):
                adj[kc.ACT_PICK_ONION_PILE] += 6.0
    if mode == MODE_COOKER_STAY:
        if inv == 1:
            if valid[kc.ACT_PICK_PLATE_CNT] and min_ac <= 16 and ot_inv != 5:
                adj[kc.ACT_PICK_PLATE_CNT] += 9.0
            if valid[kc.ACT_PICK_ONION_CNT]:
                adj[kc.ACT_PICK_ONION_CNT] += 8.0
        elif inv == 3:
            adj[kc.ACT_PUT_POT_A] += 4.0
            adj[kc.ACT_DROP_HANDOFF_POT] -= 4.0
        elif inv == 5:
            adj[kc.ACT_SCOOP_POT_A] += 5.0
            adj[kc.ACT_DROP_HANDOFF_PLATE] -= 4.0
    elif mode == MODE_DELIVERER:
        if inv == 1 and min_ac <= 16 and ot_inv != 5:
            adj[kc.ACT_PICK_PLATE_CNT] += 6.0
            adj[kc.ACT_PICK_PLATE_PILE] += 6.0
        elif inv == 5:
            adj[kc.ACT_SCOOP_POT_A] += 5.0
    elif mode == MODE_LOADER:
        adj[kc.ACT_PICK_PLATE_PILE] -= 5.0
        adj[kc.ACT_PICK_PLATE_CNT] -= 5.0
        adj[kc.ACT_PICK_ONION_PILE] += 3.0
        adj[kc.ACT_PUT_POT_A] += 3.0
        adj[kc.ACT_PUT_POT_B] += 3.0
    elif mode == MODE_POT_B:
        adj[kc.ACT_PUT_POT_B] += 6.0
        adj[kc.ACT_SCOOP_POT_B] += 6.0
    return np.where(valid, adj, -1e9)


COND_PAIRS = [
    (MODE_BRIDGE_BOTH, MODE_COOKER_STAY),
    (MODE_COOKER_STAY, MODE_BRIDGE_BOTH),
    (MODE_BRIDGE_PLATER, MODE_COOKER_STAY),
    (MODE_COOKER_STAY, MODE_BRIDGE_PLATER),
    (MODE_BRIDGE_ONION, MODE_COOKER_STAY),
    (MODE_COOKER_STAY, MODE_BRIDGE_ONION),
    (MODE_LOADER, MODE_DELIVERER),
    (MODE_DELIVERER, MODE_LOADER),
    (MODE_POT_B, MODE_NONE),
    (MODE_NONE, MODE_POT_B),
]


def plan_cond_chunk(sim0, geo, actors, tr0_in, tr1_in, h0s_in, h1s_in, chunk_len=36, lookahead=72, n_samples=26, seed=60000):
    rng = np.random.default_rng(seed)
    n_act = len(actors)
    specs = []
    for ai in range(n_act):
        specs.append((ai, 0.0, MODE_NONE, MODE_NONE))
    for ri, (m0, m1) in enumerate(COND_PAIRS):
        specs.append((ri % n_act, 0.0, m0, m1))
    temps = (0.35, 0.55, 0.85, 1.30)
    k_s = 0
    while len(specs) < n_samples:
        ai = k_s % n_act
        t = temps[k_s % len(temps)]
        m0, m1 = COND_PAIRS[k_s % len(COND_PAIRS)] if k_s % 2 == 1 else (MODE_NONE, MODE_NONE)
        specs.append((ai, t, m0, m1))
        k_s += 1
    M = len(specs)
    sims = [sim0.clone() for _ in range(M)]
    trs0 = [rp._clone_tracker(tr0_in) for _ in range(M)]
    trs1 = [rp._clone_tracker(tr1_in) for _ in range(M)]
    hs0 = [h0s_in[ai].copy() for ai, *_ in specs]
    hs1 = [h1s_in[ai].copy() for ai, *_ in specs]
    cache0 = [None] * M; cache1 = [None] * M
    prev_inv = [[sim0.inv[0], sim0.inv[1]] for _ in range(M)]
    prev_pos = [[(sim0.pos[0][0], sim0.pos[0][1]), (sim0.pos[1][0], sim0.pos[1][1])] for _ in range(M)]
    prev_psig = [sim0.pots_sig() for _ in range(M)]
    rec = [[] for _ in range(M)]
    scores = np.zeros(M, dtype=np.float64)
    disc = 1.0; gamma = 0.995
    H = min(lookahead, sim0.rem); cl = min(chunk_len, sim0.rem)

    for k in range(H):
        cur_obs = [s.get_obs() for s in sims]
        by_actor = [[] for _ in range(n_act)]
        for i in range(M):
            s = sims[i]
            psig = s.pots_sig(); pc = (psig != prev_psig[i]); prev_psig[i] = psig
            p0c = (s.pos[0][0], s.pos[0][1]); p1c = (s.pos[1][0], s.pos[1][1])
            n0 = (cache0[i] is None or s.inv[0] != prev_inv[i][0] or p0c == prev_pos[i][0] or pc or k % 3 == 0)
            n1 = (cache1[i] is None or s.inv[1] != prev_inv[i][1] or p1c == prev_pos[i][1] or pc or k % 3 == 0)
            prev_inv[i][0], prev_inv[i][1] = s.inv[0], s.inv[1]
            prev_pos[i][0], prev_pos[i][1] = p0c, p1c
            ai, t, m0, m1 = specs[i]
            if n0:
                f, vv, tg, _, pot = kc.extract_state_and_targets(cur_obs[i], 0, trs0[i], geo=geo)
                by_actor[ai].append((i, 0, t, m0, f, vv, hs0[i][0], tg, pot))
            if n1:
                f, vv, tg, _, pot = kc.extract_state_and_targets(cur_obs[i], 1, trs1[i], geo=geo)
                by_actor[ai].append((i, 1, t, m1, f, vv, hs1[i][0], tg, pot))
        for ai, batch in enumerate(by_actor):
            if not batch:
                continue
            lgs, nhs = actors[ai].step(
                np.asarray([x[4] for x in batch], dtype=np.float32),
                np.asarray([x[5] for x in batch], dtype=np.bool_),
                np.asarray([x[6] for x in batch], dtype=np.float32),
            )
            for j, (i, rid, t, md, _, vv, _, tg, pot) in enumerate(batch):
                lg_a = apply_cond_mode(lgs[j], vv, md, cur_obs[i], rid, geo)
                if t <= 1e-6:
                    ma = int(np.argmax(lg_a))
                else:
                    l64 = (lg_a / t).astype(np.float64); l64 -= np.max(l64)
                    pr = np.where(vv, np.exp(l64), 0.0); ps = pr.sum()
                    pr = pr / ps if ps > 0 else vv.astype(np.float64) / max(vv.sum(), 1)
                    ma = int(rng.choice(kc.NUM_MACRO_ACTIONS, p=pr))
                if rid == 0:
                    hs0[i] = nhs[j:j + 1]; cache0[i] = (ma, tg, pot)
                else:
                    hs1[i] = nhs[j:j + 1]; cache1[i] = (ma, tg, pot)
        for i in range(M):
            ma0, tg0, pot0 = cache0[i]; ma1, tg1, pot1 = cache1[i]
            a0 = kc.execute_macro_action(ma0, cur_obs[i], 0, tg0, geo, pot0, trs0[i], None)
            a1 = kc.execute_macro_action(ma1, cur_obs[i], 1, tg1, geo, pot1, trs1[i], None)
            if k < cl:
                rec[i].append((a0, a1))
            sp = sims[i].step(a0, a1)
            if sp > 0.0:
                scores[i] += disc * 20.0 * sp
            pt = sims[i].pot_timers
            for px, py in geo.pots:
                if int(pt[py, px]) == 0:
                    scores[i] -= disc * 0.22
        disc *= gamma
    for i in range(M):
        scores[i] += disc * rp._terminal_potential(sims[i])
    return rec[int(np.argmax(scores))]


maps = {m["id"]: m for m in json.loads((ROOT / "public-maps.json").read_text())}
actors = []
for p in ("runs/v3_full_s42/best_weights.npz", "runs/v4_self_spec/best_weights.npz", "runs/v4_cross_spec/ckpt_u200.npz"):
    with np.load(ROOT / p, allow_pickle=False) as w:
        actors.append(NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files}))

for mid in ("counter_circuit", "known-ring", "known-bottleneck", "known-multiroom", "known-handoff"):
    m = maps[mid]
    env = FastOvercookedEnv(m)
    obs = env.reset(np.random.default_rng(2000), random_spawn=False, swap_starts=False)
    geo = kc.get_map_geo(obs["walls"], obs["objects"])
    tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
    h0s = [a.init_hidden(1) for a in actors]; h1s = [a.init_hidden(1) for a in actors]
    plan = []; pidx = 0; tot = 0.0; br_drops = 0; br_picks = 0
    prev_br = {c: int(obs["objects"][c[1], c[0]]) for c in (geo.bridge_counters or geo.shared_counters)}
    t0 = time.perf_counter()
    for t in range(400):
        if pidx >= len(plan):
            plan = plan_cond_chunk(rp.MicroSim(obs, geo), geo, actors, tr0, tr1, h0s, h1s, seed=60000 + t)
            pidx = 0
        a0, a1 = plan[pidx]; pidx += 1
        f0, v0, _, _, _ = kc.extract_state_and_targets(obs, 0, tr0, geo=geo)
        f1, v1, _, _, _ = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
        for ai, act in enumerate(actors):
            _, hs = act.step(np.stack([f0, f1]), np.stack([v0, v1]), np.concatenate([h0s[ai], h1s[ai]]))
            h0s[ai], h1s[ai] = hs[0:1], hs[1:2]
        tr0.last_my_action = a0; tr1.last_my_action = a1
        obs, r, _, _ = env.step(a0, a1)
        tot += r
        for c in prev_br:
            o = int(obs["objects"][c[1], c[0]])
            if prev_br[c] == 2 and o in (3, 5, 9): br_drops += 1
            elif prev_br[c] in (3, 5, 9) and o == 2: br_picks += 1
            prev_br[c] = o
    print(f"{mid:18s} | soups={tot:4.1f} | br={br_drops}/{br_picks} | time={time.perf_counter()-t0:.2f}s", flush=True)
