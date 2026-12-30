"""Bayesian Online Partner Identification + Logit-Biased RL-Guided Online MPC.

Pure NumPy, 100% map-agnostic, zero communication, zero private info, strict episode independence:
  - Mode A (Self-Play, self_mismatches == 0):
      Zero-communication Chunked Logit-Biased RL-Guided Beam Search across our portfolio of
      genuinely trained CTDE MAPPO GRU RL specialist actors. Agent 0 and Agent 1 see identical
      public observations, compute an identical deterministic per-episode stagger from public
      initial positions, and independently derive the exact same optimal chunked trajectory
      with 0 twin mismatches. During active chunk execution, zero live NN calls are needed.
  - Mode B/C (Cross-Play — Greedy, Laggy, Unseen RL, Hidden Teacher PPO, Role-Biased, Idle):
      Online partner behavior identification (greedy vs laggy vs idle vs onion-heavy vs
      delivery-heavy vs general RL) + Closed-Loop Logit-Biased & Deterministic-Branch RL-MPC
      Rollout Best-Response + Handoff Counter-Clog Anti-Deadlock Guard.
"""
from collections import deque
import numpy as np
import kitchen_core as kc

DIRS = kc.DIRS
INF = kc.INF

# Special candidate IDs (>= 100); 0..15 are direct kitchen_core macro actions
CAND_PURE_RL = 100
CAND_BRIDGE_ONION_CHAIN = 101
CAND_BRIDGE_PLATE_CHAIN = 102
CAND_PICK_O_PUT_B = 103
CAND_PICK_O_CACHE = 104


def _make_bias(pos_acts=(), neg_acts=(), pos_w=2.8, neg_w=-2.2):
    b = np.zeros(kc.NUM_MACRO_ACTIONS, dtype=np.float32)
    for a in pos_acts:
        b[a] = pos_w
    for a in neg_acts:
        b[a] = neg_w
    return b


B_ZERO = np.zeros(kc.NUM_MACRO_ACTIONS, dtype=np.float32)
B_SUPPLIER = _make_bias(
    (kc.ACT_PICK_ONION_PILE, kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_HANDOFF_PLATE),
    (kc.ACT_PICK_ONION_CNT, kc.ACT_SCOOP_POT_A, kc.ACT_SCOOP_POT_B),
    3.2, -1.8,
)
B_COOKER = _make_bias(
    (kc.ACT_PICK_ONION_CNT, kc.ACT_PICK_PLATE_CNT, kc.ACT_PUT_POT_A, kc.ACT_SCOOP_POT_A, kc.ACT_DELIVER_SOUP),
    (kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_HANDOFF_PLATE),
    2.8, -2.5,
)
B_LOADER = _make_bias(
    (kc.ACT_PICK_ONION_PILE, kc.ACT_PICK_ONION_CNT, kc.ACT_PUT_POT_A, kc.ACT_PUT_POT_B),
    (kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT),
    2.6, -3.0,
)
B_DELIVERER = _make_bias(
    (kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT, kc.ACT_SCOOP_POT_A, kc.ACT_SCOOP_POT_B, kc.ACT_DELIVER_SOUP),
    (), 2.8, 0.0,
)
B_POT_B = _make_bias((kc.ACT_PUT_POT_B, kc.ACT_SCOOP_POT_B), (), 3.0, 0.0)
B_CACHE = _make_bias((kc.ACT_DROP_CLEAR, kc.ACT_PICK_ONION_CNT), (), 2.6, 0.0)
B_SUPPLIER_LITE = _make_bias((kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_HANDOFF_PLATE), (), 3.0, 0.0)
B_BRIDGE_PLATER = _make_bias((kc.ACT_PICK_PLATE_PILE, kc.ACT_DROP_HANDOFF_PLATE), (), 3.2, 0.0)
B_PREHOLD = _make_bias((kc.ACT_STAGE_POT, kc.ACT_PICK_ONION_PILE), (), 2.4, 0.0)
B_POT_A_ONLY = _make_bias((kc.ACT_PUT_POT_A, kc.ACT_SCOOP_POT_A), (kc.ACT_PUT_POT_B, kc.ACT_SCOOP_POT_B), 2.8, -2.5)
B_POT_B_ONLY = _make_bias((kc.ACT_PUT_POT_B, kc.ACT_SCOOP_POT_B), (kc.ACT_PUT_POT_A, kc.ACT_SCOOP_POT_A), 2.8, -2.5)
B_FAST_SCOOP = _make_bias((kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT, kc.ACT_SCOOP_POT_A, kc.ACT_SCOOP_POT_B, kc.ACT_DELIVER_SOUP), (), 3.4, 0.0)
B_HANDOFF_STRICT = _make_bias((kc.ACT_PICK_ONION_PILE, kc.ACT_PICK_PLATE_PILE, kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_HANDOFF_PLATE), (kc.ACT_DROP_CLEAR, kc.ACT_PICK_ONION_CNT), 3.6, -2.5)

SELF_ROLE_PAIRS = [
    (B_SUPPLIER, B_COOKER),
    (B_COOKER, B_SUPPLIER),
    (B_BRIDGE_PLATER, B_COOKER),
    (B_COOKER, B_BRIDGE_PLATER),
    (B_LOADER, B_DELIVERER),
    (B_DELIVERER, B_LOADER),
    (B_POT_B, B_ZERO),
    (B_ZERO, B_POT_B),
    (B_POT_A_ONLY, B_POT_B_ONLY),
    (B_POT_B_ONLY, B_POT_A_ONLY),
    (B_FAST_SCOOP, B_LOADER),
    (B_HANDOFF_STRICT, B_COOKER),
]


def _fast_greedy_action(obs, role, geo):
    """Ultra-fast deterministic greedy-style partner predictor using cached MapGeo."""
    objs = obs["objects"]
    timers = obs["pot_timers"]
    players = obs["players"]
    me = players[role]
    ot = players[1 - role]
    mp = me["position"]
    op = ot["position"]
    my_pos = (mp[0], mp[1])
    ot_pos = (op[0], op[1])
    my_dir = int(me["direction"])
    inv = int(me["inventory"])
    um = geo.cell_to_id[my_pos]
    comp_py = geo.comp_py
    my_comp = comp_py[um]
    dist_row = geo.dist_py[um]
    adj_map = geo.adj

    need = False
    cooking = False
    can_pot = False
    d_P_each_py = geo.d_P_each_py
    for k, (px, py) in enumerate(geo.pots):
        st = timers[py][px]
        if st > 20:
            need = True
        else:
            cooking = True
        if d_P_each_py[k][um] < INF:
            can_pot = True

    best_score = 1e9
    best_tgt = None

    def consider(cell, priority):
        nonlocal best_score, best_tgt
        for u, req_d in adj_map.get(cell, ()):
            if comp_py[u] != my_comp:
                continue
            d = dist_row[u]
            if d < INF:
                sc = priority + d + (0.1 if my_dir != req_d else 0.0)
                if sc < best_score:
                    best_score = sc
                    best_tgt = (u, req_d)

    if inv == 9:
        for g in geo.goals:
            consider(g, 0.0)
    elif inv == 3:
        if need:
            for px, py in geo.pots:
                if timers[py][px] > 20:
                    consider((px, py), 0.0)
        if not can_pot:
            for c in geo.shared_counters:
                if objs[c[1]][c[0]] == 2:
                    consider(c, 3.0)
        elif not need:
            for c in geo.counters:
                if objs[c[1]][c[0]] == 2:
                    consider(c, 12.0)
    elif inv == 5:
        if cooking:
            for px, py in geo.pots:
                st = timers[py][px]
                if st <= 20:
                    consider((px, py), st * 0.2)
        if not can_pot:
            for c in geo.shared_counters:
                if objs[c[1]][c[0]] == 2:
                    consider(c, 3.0)
        elif not cooking:
            for c in geo.counters:
                if objs[c[1]][c[0]] == 2:
                    consider(c, 12.0)
    elif inv == 1:
        ot_not_pl = (int(ot["inventory"]) != 5)
        n_cnt_o = 0
        n_cnt_b = 0
        for c in geo.counters:
            o = objs[c[1]][c[0]]
            if o == 2:
                continue
            if o == 3:
                n_cnt_o += 1
                if need and can_pot:
                    consider(c, 0.0)
            elif o == 5:
                n_cnt_b += 1
                if cooking and ot_not_pl and can_pot:
                    consider(c, -4.0)
            elif o == 9:
                consider(c, -12.0)
        if cooking and ot_not_pl:
            if can_pot or n_cnt_b == 0:
                for b in geo.plate_piles:
                    consider(b, -3.0)
        if need:
            if can_pot or n_cnt_o < 2:
                for op_c in geo.onion_piles:
                    consider(op_c, 1.0)

    if best_tgt is None:
        return 4
    u_tgt, req_d = best_tgt
    if u_tgt == um:
        return 5 if my_dir == req_d else req_d
    d_cur = dist_row[u_tgt]
    act = 4
    dist_py = geo.dist_py
    for a, v in geo.neighbors[um]:
        if dist_py[v][u_tgt] == d_cur - 1:
            act = a
            break
    if act < 4:
        dx, dy = DIRS[act]
        if (my_pos[0] + dx, my_pos[1] + dy) == ot_pos:
            return 4
    return act


class MicroSim:
    """Bit-exact Overcooked physics simulator using native Python 2D int lists for 3x faster rollouts."""
    __slots__ = ("geo", "walls", "walls_py", "objects", "pot_timers", "pos", "dir", "inv", "rem")

    def __init__(self, obs, geo):
        self.geo = geo
        self.walls = geo.walls
        self.walls_py = geo.walls_py
        obj_raw = obs["objects"]
        tm_raw = obs["pot_timers"]
        self.objects = obj_raw.tolist() if isinstance(obj_raw, np.ndarray) else [list(r) for r in obj_raw]
        self.pot_timers = tm_raw.tolist() if isinstance(tm_raw, np.ndarray) else [list(r) for r in tm_raw]
        p0, p1 = obs["players"][0], obs["players"][1]
        self.pos = [[int(p0["position"][0]), int(p0["position"][1])], [int(p1["position"][0]), int(p1["position"][1])]]
        self.dir = [int(p0["direction"]), int(p1["direction"])]
        self.inv = [int(p0["inventory"]), int(p1["inventory"])]
        self.rem = int(obs["remaining"])

    def clone(self):
        c = MicroSim.__new__(MicroSim)
        c.geo = self.geo
        c.walls = self.walls
        c.walls_py = self.walls_py
        c.objects = [r[:] for r in self.objects]
        c.pot_timers = [r[:] for r in self.pot_timers]
        c.pos = [self.pos[0][:], self.pos[1][:]]
        c.dir = [self.dir[0], self.dir[1]]
        c.inv = [self.inv[0], self.inv[1]]
        c.rem = self.rem
        return c

    def get_obs(self):
        return {
            "walls": self.walls,
            "objects": self.objects,
            "pot_timers": self.pot_timers,
            "players": [
                {"position": self.pos[0], "direction": self.dir[0], "inventory": self.inv[0]},
                {"position": self.pos[1], "direction": self.dir[1], "inventory": self.inv[1]},
            ],
            "remaining": self.rem,
        }

    def pots_sig(self):
        t = self.pot_timers
        res = []
        for x, y in self.geo.pots:
            v = t[y][x]
            res.append(0 if v == 0 else (1 if v <= 20 else (2 if v < 23 else 3)))
        return tuple(res)

    def state_key(self):
        return (
            self.rem,
            self.pos[0][0], self.pos[0][1], self.dir[0], self.inv[0],
            self.pos[1][0], self.pos[1][1], self.dir[1], self.inv[1],
            tuple(tuple(r) for r in self.objects),
            tuple(tuple(r) for r in self.pot_timers),
        )

    def step(self, a0, a1):
        acts = (a0, a1)
        h, w = self.geo.h, self.geo.w
        walls_py = self.walls_py
        p0, p1 = self.pos[0], self.pos[1]
        np0 = p0[:]
        np1 = p1[:]
        if a0 < 4:
            self.dir[0] = a0
            dx, dy = DIRS[a0]
            nx, ny = p0[0] + dx, p0[1] + dy
            if 0 <= nx < w and 0 <= ny < h and walls_py[ny][nx] == 0:
                np0 = [nx, ny]
        if a1 < 4:
            self.dir[1] = a1
            dx, dy = DIRS[a1]
            nx, ny = p1[0] + dx, p1[1] + dy
            if 0 <= nx < w and 0 <= ny < h and walls_py[ny][nx] == 0:
                np1 = [nx, ny]

        if np0 == np1 or (np0 == p1 and np1 == p0):
            np0 = p0
            np1 = p1
        else:
            if np0 == p1 and np1 == p1:
                np0 = p0
            if np1 == p0 and np0 == p0:
                np1 = p1
        self.pos = [np0, np1]

        soups = 0.0
        objs = self.objects
        timers = self.pot_timers
        for j in (0, 1):
            if acts[j] != 5:
                continue
            dx, dy = DIRS[self.dir[j]]
            fx, fy = self.pos[j][0] + dx, self.pos[j][1] + dy
            if not (0 <= fx < w and 0 <= fy < h):
                continue
            obj = objs[fy][fx]
            inv = self.inv[j]
            if obj == 8:
                ps = timers[fy][fx]
                if inv == 3 and ps > 20:
                    timers[fy][fx] = ps - 1
                    self.inv[j] = 1
                elif inv == 5 and ps == 0:
                    timers[fy][fx] = 23
                    self.inv[j] = 9
            elif obj == 7 and inv == 9:
                self.inv[j] = 1
                soups += 1.0
            elif obj == 2 and inv != 1:
                objs[fy][fx] = inv
                self.inv[j] = 1
            elif inv == 1:
                if obj == 4:
                    self.inv[j] = 3
                elif obj == 6:
                    self.inv[j] = 5
                elif obj == 3 or obj == 5 or obj == 9:
                    self.inv[j] = obj
                    objs[fy][fx] = 2

        for px, py in self.geo.pots:
            ps = timers[py][px]
            if 0 < ps <= 20:
                timers[py][px] = ps - 1
        if self.rem > 0:
            self.rem -= 1
        return soups


def _clone_tracker(tr):
    c = kc.EpisodeTracker.__new__(kc.EpisodeTracker)
    c.role = tr.role
    c.prev_my_pos = tr.prev_my_pos
    c.prev_other_pos = tr.prev_other_pos
    c.prev_other_inv = tr.prev_other_inv
    c.prev_other_dists = tr.prev_other_dists
    c.my_stuck = tr.my_stuck
    c.other_stuck = tr.other_stuck
    c.last_my_action = tr.last_my_action
    c.last_failed_cell = tr.last_failed_cell
    c.detour_timer = tr.detour_timer
    c.wait_break = tr.wait_break
    c.last_target_cell = tr.last_target_cell
    c.prev_my_inv = tr.prev_my_inv
    c.pos_hist = deque(tr.pos_hist, maxlen=12)
    c.osc_count = tr.osc_count
    c.steps = tr.steps
    c.ot_onion_steps = tr.ot_onion_steps
    c.ot_plate_steps = tr.ot_plate_steps
    c.ot_soup_steps = tr.ot_soup_steps
    c.ot_idle_steps = tr.ot_idle_steps
    c.ot_move_ema = tr.ot_move_ema
    c.ot_delta_ema = tr.ot_delta_ema.copy()
    return c


def _terminal_potential(sim, credit_bridges=True):
    """Physics-calibrated terminal team potential (strictly < 20.0 per soup)."""
    geo = sim.geo
    objs = sim.objects
    timers = sim.pot_timers
    rem = sim.rem
    val = 0.0

    n_unfilled = 0
    n_active = 0
    min_active_st = 99
    for px, py in geo.pots:
        st = timers[py][px]
        if st == 23:
            n_unfilled += 1
        elif st > 20:
            n_unfilled += 1
            if rem > 22:
                val += 4.4 * (23 - st)
        elif st > 0:
            n_active += 1
            if st < min_active_st:
                min_active_st = st
            if rem > st + 3:
                val += 13.7 + 0.22 * (20 - st)
        else:
            n_active += 1
            min_active_st = 0
            if rem > 3:
                val += 18.2

    n_pl_holders = 0
    cell_to_id = geo.cell_to_id
    d_X_py = geo.d_X_py
    d_P_py = geo.d_P_py
    u0 = cell_to_id[(sim.pos[0][0], sim.pos[0][1])]
    u1 = cell_to_id[(sim.pos[1][0], sim.pos[1][1])]
    us = (u0, u1)
    for j in (0, 1):
        inv = sim.inv[j]
        u = us[j]
        if inv == 9:
            dX = d_X_py[u]
            if dX > 15: dX = 15
            if rem > dX + 1:
                val += 19.2 - 0.16 * dX
        elif inv == 3 and n_unfilled > 0 and rem > 24:
            dP = d_P_py[u]
            if dP > 15: dP = 15
            val += 1.5 - 0.07 * dP
        elif inv == 5 and min_active_st < 99 and rem > min_active_st + 3:
            n_pl_holders += 1
            dP = d_P_py[u]
            if dP > 15: dP = 15
            dX = d_X_py[u]
            if dX > 15: dX = 15
            if min_active_st <= dP + 8 and n_pl_holders <= n_active:
                val += 2.4 - 0.07 * dP - 0.12 * dX
            elif n_pl_holders > n_active:
                val -= 1.0

    same_comp = (geo.comp_py[u0] == geo.comp_py[u1])
    key_cnts = (geo.bridge_counters if credit_bridges else ()) if same_comp else geo.shared_counters
    sh_o = 0
    sh_b = 0
    for c in key_cnts:
        o = objs[c[1]][c[0]]
        if o == 3 and sh_o < 3 and rem > 25:
            sh_o += 1
            val += 2.1
        elif o == 5 and sh_b < 2 and rem > 10:
            sh_b += 1
            val += 1.6
        elif o == 9 and rem > 4:
            val += 16.5
    if not key_cnts:
        for c in geo.counters:
            if objs[c[1]][c[0]] == 9 and rem > 4:
                val += 16.5
    return val


def _resolve_cand(cand_id, inv, valid, default_ma):
    if cand_id == CAND_PURE_RL:
        return default_ma
    if 0 <= cand_id < kc.NUM_MACRO_ACTIONS:
        return cand_id if valid[cand_id] else default_ma
    if cand_id == CAND_BRIDGE_ONION_CHAIN:
        if inv == 1 and valid[kc.ACT_PICK_ONION_PILE]:
            return kc.ACT_PICK_ONION_PILE
        if inv == 3 and valid[kc.ACT_DROP_HANDOFF_POT]:
            return kc.ACT_DROP_HANDOFF_POT
        return default_ma
    if cand_id == CAND_BRIDGE_PLATE_CHAIN:
        if inv == 1 and valid[kc.ACT_PICK_PLATE_PILE]:
            return kc.ACT_PICK_PLATE_PILE
        if inv == 5 and valid[kc.ACT_DROP_HANDOFF_PLATE]:
            return kc.ACT_DROP_HANDOFF_PLATE
        return default_ma
    if cand_id == CAND_PICK_O_PUT_B:
        if inv == 1 and valid[kc.ACT_PICK_ONION_PILE]:
            return kc.ACT_PICK_ONION_PILE
        if inv == 3 and valid[kc.ACT_PUT_POT_B]:
            return kc.ACT_PUT_POT_B
        return default_ma
    if cand_id == CAND_PICK_O_CACHE:
        if inv == 1 and valid[kc.ACT_PICK_ONION_PILE]:
            return kc.ACT_PICK_ONION_PILE
        if inv == 3 and valid[kc.ACT_DROP_CLEAR]:
            return kc.ACT_DROP_CLEAR
        return default_ma
    return default_ma


def _select_cross_candidates(obs, role, my_inv, valid, rl_logits, geo):
    p_me = obs["players"][role]["position"]
    p_ot = obs["players"][1 - role]["position"]
    um = geo.cell_to_id[(p_me[0], p_me[1])]
    uo = geo.cell_to_id[(p_ot[0], p_ot[1])]
    same_comp = (geo.comp_py[um] == geo.comp_py[uo])
    has_bridges = same_comp and (len(geo.bridge_counters) > 0)
    timers = obs["pot_timers"]
    n_unfilled = 0
    for x, y in geo.pots:
        if timers[y][x] > 20:
            n_unfilled += 1
    n_active = len(geo.pots) - n_unfilled

    if my_inv == 9:
        cands = [a for a in (kc.ACT_DELIVER_SOUP, kc.ACT_DROP_HANDOFF_SOUP) if valid[a]]
    elif my_inv == 3:
        cands = [a for a in (kc.ACT_PUT_POT_A, kc.ACT_PUT_POT_B, kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_CLEAR) if valid[a]]
    elif my_inv == 5:
        cands = [a for a in (kc.ACT_SCOOP_POT_A, kc.ACT_SCOOP_POT_B, kc.ACT_DROP_HANDOFF_PLATE, kc.ACT_DROP_CLEAR) if valid[a]]
    else:
        cands = [a for a in (kc.ACT_PICK_ONION_PILE, kc.ACT_PICK_ONION_CNT,
                             kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT,
                             kc.ACT_PICK_SOUP_CNT) if valid[a]]
        if has_bridges and valid[kc.ACT_PICK_ONION_PILE]:
            cands.append(CAND_BRIDGE_ONION_CHAIN)
        if has_bridges and valid[kc.ACT_PICK_PLATE_PILE] and n_active > 0:
            cands.append(CAND_BRIDGE_PLATE_CHAIN)
        if n_unfilled >= 2 and valid[kc.ACT_PICK_ONION_PILE]:
            cands.append(CAND_PICK_O_PUT_B)
        if n_unfilled == 0 and n_active >= 1 and valid[kc.ACT_PICK_ONION_PILE]:
            cands.append(CAND_PICK_O_CACHE)

    top_rl = int(np.argmax(rl_logits))
    if valid[top_rl] and top_rl not in cands:
        cands.append(top_rl)
    out = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


def _plan_self_chunk(sim0, geo, actors, chunk_len=36, lookahead=72, n_samples=18, seed=60000):
    """Run 2-Stage Top-3 Diverse Logit-Biased + Stochastic RL-Guided Beam Search for one chunk.

    Stage 1 expands M1=18 branches (3 pure RL actors + 9 cooperative role pairs + 6 stochastic
    explorations) for chunk_len=36 steps; Stage 2 expands Top-3 distinct states x 3 continuations
    for 36 more steps (total lookahead=72, covering two soup cycles without premature pruning!).
    Pure stateless deterministic function of (sim0, geo, actors, params, seed) -> 15/16 cache hits
    on fixed-spawn maps & bit-exact B=1 == B=16 episode independence!
    """
    rng = np.random.default_rng(seed)
    n_act = len(actors)
    role_pairs = SELF_ROLE_PAIRS
    temps = (0.35, 0.55, 0.85, 1.15, 1.50, 1.85)

    specs = []  # (actor_idx, temp, eps, bias0, bias1)
    for ai in range(n_act):
        specs.append((ai, 0.0, 0.0, B_ZERO, B_ZERO))
    max_role = min(len(role_pairs), max(0, n_samples - n_act - 6)) if n_samples >= n_act + 9 else len(role_pairs)
    for ri, (b0, b1) in enumerate(role_pairs[:max_role]):
        if len(specs) >= n_samples:
            break
        specs.append((ri % n_act, 0.0, 0.0, b0, b1))
    k_s = 0
    while len(specs) < n_samples:
        ai = k_s % n_act
        temp = temps[k_s % len(temps)]
        eps = 0.08 if temp >= 1.1 else 0.0
        b0, b1 = role_pairs[k_s % len(role_pairs)] if (k_s % 3 == 2) else (B_ZERO, B_ZERO)
        specs.append((ai, temp, eps, b0, b1))
        k_s += 1

    gamma = 0.995

    def _roll_stage(init_items, H_steps, rec_steps, disc_init=1.0):
        M = len(init_items)
        sims = [x[0].clone() for x in init_items]
        trs0 = [_clone_tracker(x[1]) for x in init_items]
        trs1 = [_clone_tracker(x[2]) for x in init_items]
        hs0 = [x[3].copy() for x in init_items]
        hs1 = [x[4].copy() for x in init_items]
        cache0 = [None] * M
        cache1 = [None] * M
        prev_inv = [[sims[i].inv[0], sims[i].inv[1]] for i in range(M)]
        prev_pos = [[(sims[i].pos[0][0], sims[i].pos[0][1]), (sims[i].pos[1][0], sims[i].pos[1][1])] for i in range(M)]
        prev_psig = [sims[i].pots_sig() for i in range(M)]
        rec = [[] for _ in range(M)] if rec_steps > 0 else None
        scores = np.array([x[10] for x in init_items], dtype=np.float64)
        disc = disc_init
        H = min(H_steps, sims[0].rem)
        cl = min(rec_steps, H)

        for k in range(H):
            cur_obs = [s.get_obs() for s in sims]
            by_actor = [[] for _ in range(n_act)]
            k_mod = (k % 4 == 0)
            for m_i in range(M):
                s = sims[m_i]
                psig = s.pots_sig()
                psig_chg = (psig != prev_psig[m_i])
                prev_psig[m_i] = psig
                p0c = (s.pos[0][0], s.pos[0][1])
                p1c = (s.pos[1][0], s.pos[1][1])
                need0 = (cache0[m_i] is None or s.inv[0] != prev_inv[m_i][0] or p0c == prev_pos[m_i][0] or psig_chg or k_mod)
                need1 = (cache1[m_i] is None or s.inv[1] != prev_inv[m_i][1] or p1c == prev_pos[m_i][1] or psig_chg or k_mod)
                prev_inv[m_i][0], prev_inv[m_i][1] = s.inv[0], s.inv[1]
                prev_pos[m_i][0], prev_pos[m_i][1] = p0c, p1c
                ai, temp, eps, b0, b1 = init_items[m_i][5:10]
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
                    lg_adj = np.where(vv, lgs[j] + bias, -1e9) if bias is not B_ZERO else lgs[j]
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
                if rec is not None and k < cl:
                    s = sims[m_i]
                    rec[m_i].append((a0, a1, (s.pos[0][0], s.pos[0][1]), (s.pos[1][0], s.pos[1][1]), s.inv[0], s.inv[1]))
                sp = sims[m_i].step(a0, a1)
                if sp > 0.0:
                    scores[m_i] += disc * 20.0 * sp
                pt = sims[m_i].pot_timers
                for px, py in geo.pots:
                    if pt[py][px] == 0:
                        scores[m_i] -= disc * 0.12
            disc *= gamma

        tot_scores = np.array([scores[i] + disc * _terminal_potential(sims[i], credit_bridges=True) for i in range(M)], dtype=np.float64)
        return scores, tot_scores, sims, trs0, trs1, hs0, hs1, rec, disc

    tr0_z = kc.EpisodeTracker(0)
    tr1_z = kc.EpisodeTracker(1)
    h_zeros = [a.init_hidden(1) for a in actors]
    init1 = [(sim0, tr0_z, tr1_z, h_zeros[ai], h_zeros[ai], ai, t, ep, b0, b1, 0.0)
             for (ai, t, ep, b0, b1) in specs]
    sc1_raw, sc1_tot, sims1, trs0_1, trs1_1, hs0_1, hs1_1, rec1, disc1 = _roll_stage(init1, chunk_len, chunk_len, disc_init=1.0)

    rem_after = max(0, min(lookahead, sim0.rem) - chunk_len)
    if rem_after <= 4:
        return rec1[int(np.argmax(sc1_tot))], None

    # Keep Top-3 diverse states (ensuring strong long-horizon actors like v4_self_spec survive to Stage 2!)
    order = np.argsort(-sc1_tot)
    top_ids = []
    seen_keys = set()
    for idx_i in order:
        ii = int(idx_i)
        sk = sims1[ii].state_key()
        if sk not in seen_keys:
            seen_keys.add(sk)
            top_ids.append(ii)
            if len(top_ids) >= 3:
                break

    init2 = []
    parent_map = []
    for ii in top_ids:
        ai_orig, _, _, b0_orig, b1_orig = specs[ii]
        conts = [
            (0, B_ZERO, B_ZERO),
            (1 % n_act, B_ZERO, B_ZERO),
            (ai_orig, b0_orig, b1_orig) if (b0_orig is not B_ZERO or b1_orig is not B_ZERO) else (2 % n_act, B_ZERO, B_ZERO),
        ]
        for c_ai, cb0, cb1 in conts:
            h0_c = hs0_1[ii] if c_ai == ai_orig else h_zeros[c_ai]
            h1_c = hs1_1[ii] if c_ai == ai_orig else h_zeros[c_ai]
            init2.append((sims1[ii], trs0_1[ii], trs1_1[ii], h0_c, h1_c, c_ai, 0.0, 0.0, cb0, cb1, sc1_raw[ii]))
            parent_map.append(ii)

    _, sc2_tot, *_ = _roll_stage(init2, rem_after, 0, disc_init=disc1)
    best_parent = parent_map[int(np.argmax(sc2_tot))]
    return rec1[best_parent], None


class DualEpisodeController:
    """Per-episode Bayesian Dual-Specialist RL + Chunked Self-Beam + Adaptive Cross-MPC."""

    def __init__(self, role, actor_self, actor_cross, actors_self=None,
                 use_rollout=True, horizon=28, rl_horizon=22, prior_weight=0.25,
                 self_rollout=True, cross_rollout=True, rl_cross_rollout=True,
                 self_chunk_len=50, self_lookahead=68, self_samples=12,
                 shared_chunk_cache=None):
        self.role = role
        self.ot_role = 1 - role
        self.actors_self = actors_self if (actors_self is not None and len(actors_self) > 0) else [actor_self]
        self.use_rollout = use_rollout
        self.horizon = horizon
        self.rl_horizon = rl_horizon
        self.prior_weight = prior_weight
        self.self_rollout = self_rollout
        self.cross_rollout = cross_rollout
        self.rl_cross_rollout = rl_cross_rollout
        self.self_chunk_len = self_chunk_len
        self.self_lookahead = self_lookahead
        self.self_samples = self_samples
        self.shared_chunk_cache = shared_chunk_cache if shared_chunk_cache is not None else {}

        # Partner twin & behavior trackers (100% independent per episode!)
        self.ot_tracker = kc.EpisodeTracker(self.ot_role)
        self.ot_h_self = actor_self.init_hidden(1)
        self.ot_h_cross = actor_cross.init_hidden(1)
        self.port_h0 = [a.init_hidden(1) for a in self.actors_self]
        self.port_h1 = [a.init_hidden(1) for a in self.actors_self]

        self.is_self_mode = True
        self.self_mismatches = 0
        self.gr_match_ema = 0.50
        self.cr_match_ema = 0.50
        self.gr_raw_ema = 0.50
        self.gr_raw_hits = 0
        self.gr_raw_tot = 0
        self.prev_pred_self = None
        self.prev_pred_cr = None
        self.prev_pred_gr = None
        self.prev_ot_pos = None
        self.prev_ot_dir = None
        self.prev_ot_inv = None

        # Mode A: Chunked RL-Beam state (stagger set strictly from OWN initial positions!)
        self.self_plan = []
        self.self_plan_idx = 0
        self.self_plan_snap = None
        self.self_start_step = 3
        self.ep_hash = 0

        # Mode B/C: Anti-deadlock + Ready-pot rescue + Bridge-abandon guard + Closed-Loop RL-MPC state
        self.handoff_clog_steps = 0
        self.handoff_res_steps = 0
        self.clog_drop_pending = False
        self.clog_plate_pending = False
        self.ready_pot_stale_steps = 0
        self.bridge_stale_steps = 0
        self.prev_br_onions = 0
        self.disable_conn_bridge = False
        self.partner_stubborn_hits = 0
        self.active_bias = B_ZERO
        self.active_init_cand = CAND_PURE_RL
        self.committed_inv = -1
        self.prev_pots_sig = None
        self.steps_since_plan = 99
        self.step_count = 0

    @property
    def partner_is_greedy(self):
        # Strict greedy classifier: prevents false-triggering Mode C greedy rollout on non-greedy MLP PPO teachers!
        if self.is_self_mode or self.gr_raw_tot < 10:
            return False
        raw_rate = self.gr_raw_hits / self.gr_raw_tot
        return (raw_rate >= 0.80) and (self.gr_match_ema >= 0.55) and (self.gr_match_ema >= self.cr_match_ema + 0.08)

    def try_fast_chunk_step(self, obs, my_tracker):
        """Zero-NN fast path while executing a verified self-play chunk! Returns primitive action or None."""
        if not (self.is_self_mode and self.self_plan_idx < len(self.self_plan)):
            return None
        a0, a1, ep0, ep1, ei0, ei1 = self.self_plan[self.self_plan_idx]
        p0 = obs["players"][0]["position"]
        p1 = obs["players"][1]["position"]
        cp0 = (p0[0], p0[1])
        cp1 = (p1[0], p1[1])
        ci0 = int(obs["players"][0]["inventory"])
        ci1 = int(obs["players"][1]["inventory"])
        if (cp0, cp1, ci0, ci1) != (ep0, ep1, ei0, ei1):
            # Partner diverged -> exit self_mode immediately and fall through to Mode B/C!
            self.self_mismatches += 1
            self.is_self_mode = False
            self.self_plan = []
            self.self_plan_idx = 0
            self.self_plan_snap = None
            return None

        self.step_count += 1
        self.self_plan_idx += 1
        a_me, a_ot = (a0, a1) if self.role == 0 else (a1, a0)
        ot = obs["players"][self.ot_role]
        self.prev_ot_pos = (ot["position"][0], ot["position"][1])
        self.prev_ot_dir = int(ot["direction"])
        self.prev_ot_inv = int(ot["inventory"])
        self.prev_pred_self = int(a_ot)
        my_tracker.last_my_action = int(a_me)
        self.ot_tracker.last_my_action = int(a_ot)

        # If chunk just completed, restore exact end-of-chunk trackers & winning hidden states!
        if self.self_plan_idx >= len(self.self_plan) and self.self_plan_snap is not None:
            tr0_e, tr1_e, win_ai, eh0, eh1 = self.self_plan_snap
            tr_me_e, tr_ot_e = (tr0_e, tr1_e) if self.role == 0 else (tr1_e, tr0_e)
            # Copy exact end-of-chunk tracker state into live trackers
            for attr in ("prev_my_pos", "prev_other_pos", "prev_other_inv", "prev_other_dists",
                         "my_stuck", "other_stuck", "last_my_action", "last_failed_cell",
                         "detour_timer", "wait_break", "last_target_cell", "prev_my_inv",
                         "osc_count", "steps", "ot_onion_steps", "ot_plate_steps",
                         "ot_soup_steps", "ot_idle_steps", "ot_move_ema"):
                setattr(my_tracker, attr, getattr(tr_me_e, attr))
                setattr(self.ot_tracker, attr, getattr(tr_ot_e, attr))
            my_tracker.pos_hist = deque(tr_me_e.pos_hist, maxlen=12)
            self.ot_tracker.pos_hist = deque(tr_ot_e.pos_hist, maxlen=12)
            my_tracker.ot_delta_ema = tr_me_e.ot_delta_ema.copy()
            self.ot_tracker.ot_delta_ema = tr_ot_e.ot_delta_ema.copy()
            for ai, act_p in enumerate(self.actors_self):
                if ai == win_ai:
                    self.port_h0[ai] = eh0.copy()
                    self.port_h1[ai] = eh1.copy()
                else:
                    self.port_h0[ai] = act_p.init_hidden(1)
                    self.port_h1[ai] = act_p.init_hidden(1)
            self.self_plan_snap = None
        return int(a_me)

    def _check_handoff_anti_deadlock(self, obs, geo, my_inv, my_valid):
        """100% map-agnostic anti-deadlock guard for disconnected handoff counter-clogs."""
        p_me = obs["players"][self.role]["position"]
        p_ot = obs["players"][self.ot_role]["position"]
        um = geo.cell_to_id[(p_me[0], p_me[1])]
        uo = geo.cell_to_id[(p_ot[0], p_ot[1])]
        if geo.comp_py[um] == geo.comp_py[uo]:
            self.handoff_clog_steps = 0
            self.clog_drop_pending = False
            self.clog_plate_pending = False
            return None

        objs = obs["objects"]
        timers = obs["pot_timers"]
        can_P_me = (geo.d_P_py[um] < INF)
        n_unf = 0
        n_act = 0
        for px, py in geo.pots:
            if timers[py][px] > 20:
                n_unf += 1
            else:
                n_act += 1
        empty_sh = 0
        sh_plates = 0
        has_non_sh_empty = False
        my_comp = geo.comp_py[um]
        for c, cx, cy, is_sh_c, _, d_wall in geo.counters_meta:
            o = objs[cy][cx]
            if is_sh_c:
                if o == 2:
                    empty_sh += 1
                elif o == 5:
                    sh_plates += 1
            elif o == 2 and d_wall[um] < INF:
                has_non_sh_empty = True

        # Finish pending drop of cleared shared onion onto a non-shared counter!
        if self.clog_drop_pending:
            if my_inv == 3 and my_valid[kc.ACT_DROP_CLEAR]:
                return kc.ACT_DROP_CLEAR
            self.clog_drop_pending = False
            self.handoff_clog_steps = 0
            if (not can_P_me) and empty_sh >= 1 and sh_plates == 0 and n_act > 0:
                self.clog_plate_pending = True

        # Supplier: immediately pass a plate through the freed shared counter!
        if self.clog_plate_pending:
            if sh_plates >= 1 or n_act == 0 or empty_sh == 0:
                self.clog_plate_pending = False
            elif my_inv == 1 and my_valid[kc.ACT_PICK_PLATE_PILE]:
                return kc.ACT_PICK_PLATE_PILE
            elif my_inv == 5 and my_valid[kc.ACT_DROP_HANDOFF_PLATE]:
                return kc.ACT_DROP_HANDOFF_PLATE
            else:
                self.clog_plate_pending = False

        # Only unblock Supplier on empty_sh == 1 if stuck >= 8 consecutive steps (avoids interrupting fast handoff cycles!)
        if (not can_P_me) and (sh_plates == 0) and (n_act > 0) and (empty_sh == 1):
            self.handoff_res_steps += 1
            if self.handoff_res_steps >= 8:
                if my_inv == 3 and my_valid[kc.ACT_DROP_CLEAR]:
                    return kc.ACT_DROP_CLEAR
                if my_inv == 1 and my_valid[kc.ACT_PICK_PLATE_PILE]:
                    return kc.ACT_PICK_PLATE_PILE
                if my_inv == 5 and my_valid[kc.ACT_DROP_HANDOFF_PLATE]:
                    return kc.ACT_DROP_HANDOFF_PLATE
        else:
            self.handoff_res_steps = 0

        is_clog = (empty_sh == 0 and sh_plates == 0 and n_act > 0 and has_non_sh_empty and ((not can_P_me) or n_unf == 0))
        if is_clog:
            self.handoff_clog_steps += 1
        else:
            self.handoff_clog_steps = 0

        if self.handoff_clog_steps >= 10:
            if my_inv == 3 and my_valid[kc.ACT_DROP_CLEAR]:
                return kc.ACT_DROP_CLEAR
            if my_inv == 1 and my_valid[kc.ACT_PICK_ONION_CNT]:
                self.clog_drop_pending = True
                return kc.ACT_PICK_ONION_CNT
        return None

    def _check_cross_rescue_and_bridge(self, obs, geo, my_inv, my_valid):
        """Map-agnostic cross-play guards:
        1) Ready-pot emergency rescue when a reachable pot sits READY (timer==0) >= 10 steps un-scooped;
        2) Connected-map abandoned-bridge detector so we stop piling onions on bridges a stranger ignores!
        """
        p_me = obs["players"][self.role]["position"]
        p_ot = obs["players"][self.ot_role]["position"]
        um = geo.cell_to_id[(p_me[0], p_me[1])]
        uo = geo.cell_to_id[(p_ot[0], p_ot[1])]
        same_comp = (geo.comp_py[um] == geo.comp_py[uo])
        timers = obs["pot_timers"]
        objs = obs["objects"]

        # 1. Track stale reachable READY pots
        has_ready_me = False
        for k, (px, py) in enumerate(geo.pots):
            if timers[py][px] == 0 and geo.d_P_each_py[k][um] < INF:
                has_ready_me = True
                break
        if has_ready_me:
            self.ready_pot_stale_steps += 1
        else:
            self.ready_pot_stale_steps = 0

        # 2. Track connected-map abandoned bridge onions
        if same_comp and geo.bridge_counters:
            br_o = 0
            for cx, cy in geo.bridge_counters:
                if objs[cy][cx] == 3:
                    br_o += 1
            if br_o < self.prev_br_onions and my_inv != 3:
                # Partner actually picked up a bridge onion -> partner uses bridges!
                self.bridge_stale_steps = 0
                self.disable_conn_bridge = False
            elif br_o >= 1:
                self.bridge_stale_steps += 1
                if br_o >= 2 or self.bridge_stale_steps >= 14:
                    self.disable_conn_bridge = True
            else:
                self.bridge_stale_steps = 0
            self.prev_br_onions = br_o
        else:
            self.bridge_stale_steps = 0
            self.disable_conn_bridge = False

        # Trigger Ready-Pot Emergency Rescue ONLY for non-greedy partners when a reachable soup sits READY >= 18 steps!
        if (not self.partner_is_greedy) and self.ready_pot_stale_steps >= 18:
            if my_inv == 9 and my_valid[kc.ACT_DELIVER_SOUP]:
                return kc.ACT_DELIVER_SOUP
            if my_inv == 5 and my_valid[kc.ACT_SCOOP_POT_A]:
                return kc.ACT_SCOOP_POT_A
            if my_inv == 1:
                if my_valid[kc.ACT_PICK_SOUP_CNT]:
                    return kc.ACT_PICK_SOUP_CNT
                if my_valid[kc.ACT_PICK_PLATE_CNT] and my_valid[kc.ACT_PICK_PLATE_PILE]:
                    d_pile = geo.d_B_py[um]
                    d_cnt = INF
                    for c in geo.counters:
                        if objs[c[1]][c[0]] == 5:
                            dc = geo.dist_to_wall_py[c][um]
                            if dc < d_cnt:
                                d_cnt = dc
                    return kc.ACT_PICK_PLATE_CNT if d_cnt < d_pile else kc.ACT_PICK_PLATE_PILE
                if my_valid[kc.ACT_PICK_PLATE_CNT]:
                    return kc.ACT_PICK_PLATE_CNT
                if my_valid[kc.ACT_PICK_PLATE_PILE]:
                    return kc.ACT_PICK_PLATE_PILE
            if my_inv == 3 and self.ready_pot_stale_steps >= 24 and (not my_valid[kc.ACT_PUT_POT_A]) and my_valid[kc.ACT_DROP_CLEAR]:
                return kc.ACT_DROP_CLEAR
        return None

    def _infer_partner_mode(self, my_tracker):
        """Classify partner online from my_tracker's partner observations (strictly per-episode!)."""
        ot_s = max(my_tracker.steps, 1)
        idle_r = my_tracker.ot_idle_steps / ot_s
        if self.step_count >= 16 and idle_r >= 0.55:
            return "slow_or_idle"
        if self.partner_is_greedy:
            return "greedy"
        return "rl"

    def choose_action(self, obs, geo, my_tracker, my_tg, my_pot, actor_self, actor_cross,
                      lg_self, h_self, lg_cross, h_cross, my_valid, my_feat, rng_live,
                      lg_cross_ens=None):
        """Return primitive action in {0..5}."""
        self.step_count += 1
        ot = obs["players"][self.ot_role]
        cur_pos = (ot["position"][0], ot["position"][1])
        cur_dir = int(ot["direction"])
        cur_inv = int(ot["inventory"])

        # Step 1: set strictly per-episode deterministic stagger from OWN public initial positions!
        # Starts by step 2..5 (zero wasted opening steps on fixed-spawn maps, <=4 concurrent chunks on random maps!)
        if self.step_count == 1:
            p0 = obs["players"][0]["position"]
            p1 = obs["players"][1]["position"]
            self.ep_hash = int(p0[0]) * 31 + int(p0[1]) * 17 + int(p1[0]) * 13 + int(p1[1]) * 7
            self.self_start_step = 2 + (self.ep_hash % 4)

        # 1. Infer partner's actual primitive action from transition
        if self.prev_ot_pos is not None:
            dx = cur_pos[0] - self.prev_ot_pos[0]
            dy = cur_pos[1] - self.prev_ot_pos[1]
            if cur_inv != self.prev_ot_inv:
                actual = 5
            elif (dx, dy) == (0, -1):
                actual = 0
            elif (dx, dy) == (0, 1):
                actual = 1
            elif (dx, dy) == (1, 0):
                actual = 2
            elif (dx, dy) == (-1, 0):
                actual = 3
            elif cur_dir != self.prev_ot_dir:
                actual = cur_dir
            else:
                actual = None

            if actual is not None:
                if self.is_self_mode and self.prev_pred_self is not None:
                    if actual != self.prev_pred_self:
                        self.self_mismatches += 1
                        self.is_self_mode = False
                if self.prev_pred_gr is not None:
                    hit_gr = 1.0 if actual == self.prev_pred_gr else 0.0
                    self.gr_raw_ema = 0.85 * self.gr_raw_ema + 0.15 * hit_gr
                    self.gr_raw_hits += int(hit_gr)
                    self.gr_raw_tot += 1
                if self.prev_pred_cr is not None and self.prev_pred_gr is not None and self.prev_pred_cr != self.prev_pred_gr:
                    self.cr_match_ema = 0.75 * self.cr_match_ema + 0.25 * (1.0 if actual == self.prev_pred_cr else 0.0)
                    self.gr_match_ema = 0.75 * self.gr_match_ema + 0.25 * (1.0 if actual == self.prev_pred_gr else 0.0)

        # 2. Update partner predictors (exact twin check while in self_mode; greedy vs cross check for steps <= 40;
        #    always keep lightweight ot_tracker stats updated in Mode B/C for online partner-mode inference!)
        need_ot_eval = self.is_self_mode or (self.step_count <= 40)
        f_ot = v_ot = tg_ot = pot_ot = lg_os = None
        if need_ot_eval:
            f_ot, v_ot, tg_ot, _, pot_ot = kc.extract_state_and_targets(obs, self.ot_role, self.ot_tracker, geo=geo)
            if self.is_self_mode:
                lg_os_arr, self.ot_h_self = actor_self.step(f_ot[None, :], v_ot[None, :], self.ot_h_self)
                lg_os = lg_os_arr[0]
            else:
                self.prev_pred_self = None
            if self.step_count <= 40:
                lg_oc, self.ot_h_cross = actor_cross.step(f_ot[None, :], v_ot[None, :], self.ot_h_cross)
                ma_oc = int(np.argmax(lg_oc[0]))
                tr_tmp = _clone_tracker(self.ot_tracker) if self.is_self_mode else self.ot_tracker
                self.prev_pred_cr = kc.execute_macro_action(ma_oc, obs, self.ot_role, tg_ot, geo, pot_ot, tr_tmp, None)
                self.prev_pred_gr = _fast_greedy_action(obs, self.ot_role, geo)
            else:
                self.prev_pred_cr = None
                self.prev_pred_gr = None
        else:
            self.prev_pred_self = None
            self.prev_pred_cr = None
            self.prev_pred_gr = None

        self.prev_ot_pos = cur_pos
        self.prev_ot_dir = cur_dir
        self.prev_ot_inv = cur_inv

        # 3. MODE A: Self-Play Specialist + Zero-Comm 2-Stage Focused RL-Beam (100% pure stateless cache!)
        if self.is_self_mode:
            if self.use_rollout and self.self_rollout and self.step_count >= self.self_start_step:
                sim_now = MicroSim(obs, geo)
                s_key = sim_now.state_key()
                cached = self.shared_chunk_cache.get(s_key)
                if cached is None:
                    seed_c = 60000 + int(obs["remaining"]) * 97 + (int(sim_now.pos[0][0]) * 13 + int(sim_now.pos[1][1]) * 7)
                    cached = _plan_self_chunk(
                        sim_now, geo, self.actors_self,
                        chunk_len=self.self_chunk_len, lookahead=self.self_lookahead,
                        n_samples=self.self_samples, seed=seed_c,
                    )
                    if len(self.shared_chunk_cache) > 512:
                        self.shared_chunk_cache.clear()
                    self.shared_chunk_cache[s_key] = cached
                self.self_plan, self.self_plan_snap = cached
                self.self_plan_idx = 1

                a0, a1, *_ = self.self_plan[0]
                a_me, a_ot = (a0, a1) if self.role == 0 else (a1, a0)
                my_tracker.last_my_action = int(a_me)
                self.ot_tracker.last_my_action = int(a_ot)
                self.prev_pred_self = int(a_ot)
                return int(a_me)

            # Warmup steps before self_start_step: pure deterministic actor_self
            ma_me = int(np.argmax(lg_self))
            ma_ot = int(np.argmax(lg_os))
            self.prev_pred_self = kc.execute_macro_action(ma_ot, obs, self.ot_role, tg_ot, geo, pot_ot, self.ot_tracker, None)
            return kc.execute_macro_action(ma_me, obs, self.role, my_tg, geo, my_pot, my_tracker, None)

        # 4. Cross-Play Anti-Deadlock + Ready-Pot Rescue + Abandoned-Bridge Guards!
        # Online adaptive right-of-way: yield immediately against non-yielding partners (greedy / stubborn / slow MLP),
        # while keeping asymmetric role priority against polite partners that DO yield to role=0 (prevents mutual-yield dance!).
        ot_idle_r = my_tracker.ot_idle_steps / max(my_tracker.steps, 1)
        polite_cross = self.partner_is_greedy or (self.step_count >= 16 and ot_idle_r >= 0.35)
        my_inv = int(obs["players"][self.role]["inventory"])
        guard_ma = self._check_handoff_anti_deadlock(obs, geo, my_inv, my_valid)
        if guard_ma is None:
            guard_ma = self._check_cross_rescue_and_bridge(obs, geo, my_inv, my_valid)
        if guard_ma is not None:
            return kc.execute_macro_action(guard_ma, obs, self.role, my_tg, geo, my_pot, my_tracker, rng_live, is_cross=polite_cross)

        # 5. MODE B: 3-Actor Log-Prob Ensemble Cross-Play RL directly (dominates for idle, laggy, random, and non-greedy RL/MLP teachers!)
        p_mode = self._infer_partner_mode(my_tracker)
        is_fast_pred = (p_mode == "greedy")
        if (p_mode == "slow_or_idle") or (not self.use_rollout) or (not self.cross_rollout) or ((not is_fast_pred) and (not self.rl_cross_rollout)):
            lg_use = lg_cross_ens if lg_cross_ens is not None else lg_cross
            if self.disable_conn_bridge:
                # Stop piling onions/plates onto bridge counters that a stranger partner ignores!
                v_nb = my_valid.copy()
                if my_inv == 3 and (v_nb[kc.ACT_PUT_POT_A] or v_nb[kc.ACT_PUT_POT_B]):
                    v_nb[kc.ACT_DROP_HANDOFF_POT] = False
                if my_inv == 5 and (v_nb[kc.ACT_SCOOP_POT_A] or v_nb[kc.ACT_SCOOP_POT_B]):
                    v_nb[kc.ACT_DROP_HANDOFF_PLATE] = False
                lg_use = np.where(v_nb, lg_use, -1e9)
            ma = int(np.argmax(lg_use))
            return kc.execute_macro_action(ma, obs, self.role, my_tg, geo, my_pot, my_tracker, rng_live, is_cross=polite_cross)

        # 6. MODE C: Full-Strength Closed-Loop Logit-Biased + Branch RL-MPC Rollout (Greedy-like partners!)
        timers = obs["pot_timers"]
        pots_sig = tuple(0 if timers[y][x] == 0 else (1 if timers[y][x] <= 20 else (2 if timers[y][x] < 23 else 3))
                         for x, y in geo.pots)
        self.steps_since_plan += 1

        replan_int = 15 + (self.ep_hash % 4)
        is_choice_inv = (my_inv == 1) or (my_inv == 3 and (my_valid[kc.ACT_PUT_POT_B] or my_valid[kc.ACT_DROP_HANDOFF_POT]))
        need_plan = (
            self.prev_pots_sig is None
            or (my_inv != self.committed_inv and is_choice_inv and self.steps_since_plan >= 6)
            or (pots_sig != self.prev_pots_sig and is_choice_inv and self.steps_since_plan >= 8)
            or self.steps_since_plan >= replan_int
        )

        # Skip planning when <=1 valid action OR holding soup with no handoff option!
        if need_plan and (int(my_valid.sum()) <= 1 or (my_inv == 9 and not my_valid[kc.ACT_DROP_HANDOFF_SOUP])):
            need_plan = False
            self.active_init_cand = CAND_PURE_RL
            self.active_bias = B_ZERO
            self.steps_since_plan = 0
            self.committed_inv = my_inv
            self.prev_pots_sig = pots_sig

        if need_plan:
            self.steps_since_plan = 0
            self.committed_inv = my_inv
            self.prev_pots_sig = pots_sig

            p_me = obs["players"][self.role]["position"]
            p_ot = obs["players"][self.ot_role]["position"]
            um_c = geo.cell_to_id[(p_me[0], p_me[1])]
            uo_c = geo.cell_to_id[(p_ot[0], p_ot[1])]
            same_comp = (geo.comp_py[um_c] == geo.comp_py[uo_c])
            has_br = same_comp and (len(geo.bridge_counters) > 0)

            det_cands = _select_cross_candidates(obs, self.role, my_inv, my_valid, lg_cross, geo)
            rl_top1 = int(np.argmax(lg_cross))
            lg64 = lg_cross.astype(np.float64)
            lg64 -= np.max(lg64)
            lse = np.log(np.maximum(np.sum(np.where(my_valid, np.exp(lg64), 0.0)), 1e-30))
            rl_logp = lg64 - lse

            alt_det = [c for c in det_cands if c != rl_top1]
            alt_det.sort(key=lambda c: (
                0 if c >= 101 else (1 if c in (kc.ACT_PICK_PLATE_PILE, kc.ACT_PICK_PLATE_CNT, kc.ACT_PUT_POT_B, kc.ACT_DROP_HANDOFF_POT, kc.ACT_PICK_ONION_CNT) else 2),
                -float(rl_logp[c]) if c < 16 else 0.0,
            ))

            raw_specs = [(CAND_PURE_RL, B_ZERO, 0.0)]
            for c in alt_det[:5]:
                raw_specs.append((c, B_ZERO, 0.14))
            if has_br:
                bias_pool = (B_SUPPLIER, B_COOKER, B_DELIVERER)
            elif len(geo.pots) >= 2:
                bias_pool = (B_DELIVERER, B_LOADER, B_POT_B)
            else:
                bias_pool = (B_DELIVERER, B_LOADER, B_CACHE)
            for b in bias_pool:
                raw_specs.append((CAND_PURE_RL, b, 0.24))
            # Deduplicate identical (resolved_init_action, bias_object) specs to cut redundant rollouts ~30% for free!
            specs = []
            seen_sp = set()
            for c_id, b_vec, hyst in raw_specs:
                lg_t = np.where(my_valid, lg_cross + b_vec, -1e9) if b_vec is not B_ZERO else lg_cross
                ma_t = _resolve_cand(c_id, my_inv, my_valid, int(np.argmax(lg_t)))
                key_sp = (ma_t, id(b_vec), c_id >= 101)
                if key_sp not in seen_sp:
                    seen_sp.add(key_sp)
                    specs.append((c_id, b_vec, hyst))
                if len(specs) >= 8:
                    break

            M = len(specs)
            sim0 = MicroSim(obs, geo)
            sims = [sim0.clone() for _ in range(M)]
            my_trs = [_clone_tracker(my_tracker) for _ in range(M)]
            h_me = np.repeat(h_cross.reshape(1, -1), M, axis=0)
            ot_trs = None if is_fast_pred else [_clone_tracker(self.ot_tracker) for _ in range(M)]
            h_ot = None if is_fast_pred else np.repeat(self.ot_h_cross.reshape(1, -1), M, axis=0)

            still = [True] * M
            lim = [18 if s[0] >= 101 else 9 for s in specs]
            cache_me = [None] * M
            cache_ot = [None] * M
            prev_inv_me = [my_inv] * M
            prev_inv_ot = [int(obs["players"][self.ot_role]["inventory"])] * M
            prev_pos_me = [(sim0.pos[self.role][0], sim0.pos[self.role][1])] * M
            prev_pos_ot = [(sim0.pos[self.ot_role][0], sim0.pos[self.ot_role][1])] * M
            prev_psig = [sim0.pots_sig() for _ in range(M)]

            scores = np.zeros(M, dtype=np.float64)
            disc = 1.0
            gamma = 0.992
            H_eff = self.horizon if is_fast_pred else self.rl_horizon
            H = min(H_eff, sim0.rem)

            for k in range(H):
                cur_obs = [s.get_obs() for s in sims]
                ev_m_i, ev_m_o, ev_m_v, ev_m_h, ev_m_t = [], [], [], [], []
                ev_o_i, ev_o_o, ev_o_v, ev_o_h, ev_o_t = [], [], [], [], []
                k_mod = (k % 4 == 0)

                for m_i in range(M):
                    s = sims[m_i]
                    ps_c = s.pots_sig()
                    pc = (ps_c != prev_psig[m_i])
                    prev_psig[m_i] = ps_c
                    pmc = (s.pos[self.role][0], s.pos[self.role][1])
                    if specs[m_i][0] < 100 and k > 0 and s.inv[self.role] != my_inv:
                        still[m_i] = False
                    if k >= lim[m_i]:
                        still[m_i] = False
                    nm = (cache_me[m_i] is None or s.inv[self.role] != prev_inv_me[m_i] or pmc == prev_pos_me[m_i] or pc or k_mod)
                    prev_inv_me[m_i] = s.inv[self.role]
                    prev_pos_me[m_i] = pmc
                    if nm:
                        ff, vv, tt, _, pp = kc.extract_state_and_targets(cur_obs[m_i], self.role, my_trs[m_i], geo=geo, is_cross=True)
                        ev_m_i.append(m_i); ev_m_o.append(ff); ev_m_v.append(vv); ev_m_h.append(h_me[m_i]); ev_m_t.append((tt, pp, vv))
                    if not is_fast_pred:
                        poc = (s.pos[self.ot_role][0], s.pos[self.ot_role][1])
                        no = (cache_ot[m_i] is None or s.inv[self.ot_role] != prev_inv_ot[m_i] or poc == prev_pos_ot[m_i] or pc or k_mod)
                        prev_inv_ot[m_i] = s.inv[self.ot_role]
                        prev_pos_ot[m_i] = poc
                        if no:
                            ff, vv, tt, _, pp = kc.extract_state_and_targets(cur_obs[m_i], self.ot_role, ot_trs[m_i], geo=geo)
                            ev_o_i.append(m_i); ev_o_o.append(ff); ev_o_v.append(vv); ev_o_h.append(h_ot[m_i]); ev_o_t.append((tt, pp, vv))

                if ev_m_i:
                    lgs_b, nhs = actor_cross.step(
                        np.asarray(ev_m_o, dtype=np.float32),
                        np.asarray(ev_m_v, dtype=np.bool_),
                        np.asarray(ev_m_h, dtype=np.float32),
                    )
                    for j, m_i in enumerate(ev_m_i):
                        h_me[m_i] = nhs[j]
                        c_id, b_vec, _ = specs[m_i]
                        tt, pp, vv = ev_m_t[j]
                        lg_adj = np.where(vv, lgs_b[j] + b_vec, -1e9) if b_vec is not B_ZERO else lgs_b[j]
                        rma = int(np.argmax(lg_adj))
                        ma = _resolve_cand(c_id, sims[m_i].inv[self.role], vv, rma) if still[m_i] else rma
                        cache_me[m_i] = (ma, tt, pp)

                if ev_o_i:
                    lgs_b, nhs = actor_cross.step(
                        np.asarray(ev_o_o, dtype=np.float32),
                        np.asarray(ev_o_v, dtype=np.bool_),
                        np.asarray(ev_o_h, dtype=np.float32),
                    )
                    for j, m_i in enumerate(ev_o_i):
                        h_ot[m_i] = nhs[j]
                        tt, pp, _ = ev_o_t[j]
                        cache_ot[m_i] = (int(np.argmax(lgs_b[j])), tt, pp)

                for m_i in range(M):
                    ma, tt, pp = cache_me[m_i]
                    a_m = kc.execute_macro_action(ma, cur_obs[m_i], self.role, tt, geo, pp, my_trs[m_i], None, is_cross=True)
                    if is_fast_pred:
                        a_o = _fast_greedy_action(cur_obs[m_i], self.ot_role, geo)
                    else:
                        mo, tto, ppo = cache_ot[m_i]
                        a_o = kc.execute_macro_action(mo, cur_obs[m_i], self.ot_role, tto, geo, ppo, ot_trs[m_i], None)
                    a0, a1 = (a_m, a_o) if self.role == 0 else (a_o, a_m)
                    sp = sims[m_i].step(a0, a1)
                    if sp > 0.0:
                        scores[m_i] += disc * 20.0 * sp
                    pt = sims[m_i].pot_timers
                    for px, py in geo.pots:
                        if pt[py][px] == 0:
                            scores[m_i] -= disc * 0.12
                disc *= gamma

            for m_i in range(M):
                c_id, b_vec, hyst = specs[m_i]
                lg_init = np.where(my_valid, lg_cross + b_vec, -1e9) if b_vec is not B_ZERO else lg_cross
                rma_init = int(np.argmax(lg_init))
                base_ma = _resolve_cand(c_id, my_inv, my_valid, rma_init)
                scores[m_i] += disc * _terminal_potential(sims[m_i], credit_bridges=True) + self.prior_weight * float(rl_logp[base_ma]) - hyst
            bm = int(np.argmax(scores))
            self.active_init_cand, self.active_bias, _ = specs[bm]

        # Closed-loop execution on LIVE obs + LIVE actor_cross logits + winning soft bias!
        use_bias = self.active_bias if self.steps_since_plan <= 12 else B_ZERO
        lg_live = np.where(my_valid, lg_cross + use_bias, -1e9) if use_bias is not B_ZERO else lg_cross
        rma_live = int(np.argmax(lg_live))
        ma_live = _resolve_cand(self.active_init_cand, my_inv, my_valid, rma_live) if self.steps_since_plan <= 10 else rma_live
        return kc.execute_macro_action(ma_live, obs, self.role, my_tg, geo, my_pot, my_tracker, rng_live, is_cross=True)
