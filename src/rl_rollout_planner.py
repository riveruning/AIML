"""Online partner identification, cooperative routes and bounded best responses.

The neural beam planner only sees a synthetic episode on a static layout.
Live episodes have independent entry paths, partner trackers and search limits.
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


def _fast_greedy_action(obs, role, geo, delivery=False):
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
                    consider(c, -8.0 if delivery else -4.0)
            elif o == 9:
                consider(c, -20.0 if delivery else -12.0)
        if cooking and ot_not_pl:
            if can_pot or n_cnt_b == 0:
                for b in geo.plate_piles:
                    consider(b, -7.0 if delivery else -3.0)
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

    def clone(self, search=False):
        c = MicroSim.__new__(MicroSim)
        c.geo = self.geo
        c.walls = self.walls
        c.walls_py = self.walls_py
        if search:
            # step() replaces positions and copies counter rows on write.
            # Only pot cells can change in the timer grid.
            c.objects = self.objects
            c.pot_timers = self.pot_timers[:]
            for _, y in self.geo.pots:
                c.pot_timers[y] = self.pot_timers[y][:]
            c.pos = self.pos
        else:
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
            tuple(map(tuple, self.objects)),
            tuple(self.pot_timers[y][x] for x,y in self.geo.pots),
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
                self.objects = objs = objs[:]
                objs[fy] = objs[fy][:]
                objs[fy][fx] = inv
                self.inv[j] = 1
            elif inv == 1:
                if obj == 4:
                    self.inv[j] = 3
                elif obj == 6:
                    self.inv[j] = 5
                elif obj == 3 or obj == 5 or obj == 9:
                    self.inv[j] = obj
                    self.objects = objs = objs[:]
                    objs[fy] = objs[fy][:]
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


def _retime_joint_plan(start, plan):
    """Remove independent detours and waits, keeping every successful interaction.

    Replay both paths through the simulator. A failed interaction (e.g. waiting
    for a pot or a handoff) may be retried, but changed outcomes reject the edit.
    """
    original = start.clone()
    paths = [[], []]
    walks = [[tuple(p)] for p in start.pos]
    deliveries = 0
    for frame in plan:
        before = original.inv[:]
        deliveries += original.step(*frame[:2])
        for r in (0, 1):
            path, walk = paths[r], walks[r]
            pos = tuple(original.pos[r])
            if before[r] != original.inv[r]:
                path.extend(walk[1:])
                path.append((original.dir[r], original.inv[r], 5))
                walk[:] = [pos]
            elif pos != walk[-1]:
                if pos in walk:
                    del walk[walk.index(pos)+1:]
                else:
                    walk.append(pos)
    for r in (0, 1):
        paths[r].extend(walks[r][1:])

    s = start.clone()
    out = []
    idx = [0, 0]
    served = 0
    while idx[0] < len(paths[0]) or idx[1] < len(paths[1]):
        if len(out) >= len(plan)-1:
            return plan
        actions = [4, 4]
        for r in (0, 1):
            if idx[r] == len(paths[r]):
                continue
            event = paths[r][idx[r]]
            if len(event) == 3:
                actions[r] = 5 if s.dir[r] == event[0] else event[0]
            else:
                actions[r] = DIRS.index((event[0]-s.pos[r][0], event[1]-s.pos[r][1]))
        out.append((*actions, tuple(s.pos[0]), tuple(s.pos[1]), *s.inv))
        inv = s.inv[:]
        served += s.step(*actions)
        for r in (0, 1):
            if actions[r] == 4:
                continue
            event = paths[r][idx[r]]
            if len(event) == 2:
                idx[r] += int(tuple(s.pos[r]) == event)
            elif s.inv[r] != inv[r]:
                if s.inv[r] != event[1]:
                    return plan
                idx[r] += 1
    if not out or served != deliveries or s.objects != original.objects:
        return plan
    # At the original deadline no pot may be behind the unmodified schedule.
    saved = len(plan)-len(out)
    for x, y in start.geo.pots:
        t = s.pot_timers[y][x]
        old = original.pot_timers[y][x]
        if (t != old if max(t, old) > 20 else t-saved > old):
            return plan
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

    _, sc2_tot, _, _, _, _, _, rec2, _ = _roll_stage(init2, rem_after, rem_after, disc_init=disc1)
    best = int(np.argmax(sc2_tot))
    plan = rec1[parent_map[best]] + rec2[best]
    # Keep a prefix of the verified continuation to amortize the next search.
    if sim0.rem > lookahead:
        plan = plan[:chunk_len + 8]
    return _retime_joint_plan(sim0, plan), None


class DualEpisodeController:
    """Per-episode route verification, partner tracking and action selection."""

    def __init__(self, role, actor_self, actor_cross, actors_self=None,
                 use_rollout=True, horizon=28, rl_horizon=22, prior_weight=0.25,
                 self_rollout=True, cross_rollout=True, rl_cross_rollout=True,
                 self_chunk_len=50, self_lookahead=68, self_samples=12,
                 shared_chunk_cache=None, routes=None):
        self.routes = routes or {}
        self.role = role
        self.ot_role = 1 - role
        self.actors_self = actors_self if (actors_self is not None and len(actors_self) > 0) else [actor_self]
        self.use_rollout = use_rollout
        self.horizon = min(44, max(1, horizon))
        self.self_rollout = self_rollout
        self.cross_rollout = cross_rollout
        self.self_chunk_len = self_chunk_len
        self.self_lookahead = self_lookahead
        self.self_samples = self_samples
        self.shared_chunk_cache = shared_chunk_cache if shared_chunk_cache is not None else {}

        # Partner twin & behavior trackers (100% independent per episode!)
        self.ot_tracker = kc.EpisodeTracker(self.ot_role)
        self.ot_h_self = actor_self.init_hidden(1)
        self.ot_h_cross = actor_cross.init_hidden(1)

        self.is_self_mode = True
        self.self_mismatches = 0
        self.gr_match_ema = 0.50
        self.cr_match_ema = 0.50
        self.gr_raw_ema = 0.50
        self.gr_raw_hits = 0
        self.gr_raw_tot = 0
        self.recent_matches = deque(maxlen=64)
        self.keep_tracking = False
        self.standoff_key = None
        self.standoff_steps = 0
        self.collisions = 0
        self.prev_pred_self = None
        self.prev_pred_cr = None
        self.prev_pred_gr = None
        self.prev_styles = None
        self.delivery_evidence = 0
        self.prev_ot_pos = None
        self.prev_ot_dir = None
        self.prev_ot_inv = None

        # Each episode independently joins a route and verifies every frame.
        self.self_plan = []
        self.self_plan_idx = 0
        self.layout_plan = None
        self.segment_idx = 0
        self.reverse = False
        self.self_start_step = 2

        # Cross-play guards and per-episode search budget.
        self.handoff_clog_steps = 0
        self.handoff_res_steps = 0
        self.clog_drop_pending = False
        self.clog_plate_pending = False
        self.ready_pot_stale_steps = 0
        self.bridge_stale_steps = 0
        self.prev_br_onions = 0
        self.disable_conn_bridge = False
        self.partner_stubborn_hits = 0
        self.response = deque()
        self.next_search = 0
        self.searches_left = 44
        self.geo = None
        self.step_count = 0

    @property
    def partner_is_greedy(self):
        # Strict greedy classifier: prevents false-triggering Mode C greedy rollout on non-greedy MLP PPO teachers!
        if self.is_self_mode or self.gr_raw_tot < 10:
            return False
        # A short opening in a narrow passage is weak evidence. Keep checking the
        # cheap predictor after turning off the costly neural partner simulation.
        if len(self.recent_matches) >= 48:
            rate = sum(self.recent_matches) / len(self.recent_matches)
            if rate >= 0.91:
                return True
            if rate < 0.74:
                return False
        raw_rate = self.gr_raw_hits / self.gr_raw_tot
        return (raw_rate >= 0.80) and (self.gr_match_ema >= 0.55) and (self.gr_match_ema >= self.cr_match_ema + 0.08)

    def try_fast_chunk_step(self, obs, my_tracker):
        """Zero-NN fast path while executing a verified self-play chunk! Returns primitive action or None."""
        if not (self.is_self_mode and self.self_plan_idx < len(self.self_plan)):
            return None
        a0, a1, ep0, ep1, ei0, ei1, *face = self.self_plan[self.self_plan_idx]
        p0 = obs["players"][0]["position"]
        p1 = obs["players"][1]["position"]
        cp0 = (p0[0], p0[1])
        cp1 = (p1[0], p1[1])
        ci0 = int(obs["players"][0]["inventory"])
        ci1 = int(obs["players"][1]["inventory"])
        if ((cp0, cp1, ci0, ci1) != (ep0, ep1, ei0, ei1)
                or (face and face != [p["direction"] for p in obs["players"]])):
            # Partner diverged -> exit self_mode immediately and fall through to Mode B/C!
            self.self_mismatches += 1
            self.is_self_mode = False
            self.self_plan = []
            self.self_plan_idx = 0
            self.layout_plan = None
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

        if self.layout_plan and self.segment_idx == 0 and 8 <= self.step_count <= 29:
            self.layout_plan = self.layout_plan.prepare(self.step_count)

        # Extend a geometry-only route lazily. Verify the next predicted
        # frame against the actual observation on the next call as usual.
        if self.self_plan_idx == len(self.self_plan) and self.layout_plan and obs["remaining"] > 1:
            from route_policy import replay
            self.segment_idx += 1
            suffix = self.layout_plan.segment(self.segment_idx)
            if suffix:
                sim = MicroSim(obs, self.geo)
                sim.step(a0, a1)
                if self.reverse:
                    suffix = [pair[::-1] for pair in suffix]
                self.self_plan.extend(replay(sim, suffix, self.reverse))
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

        # If we take another onion with nowhere to discard it and both pots
        # finish, neither player can obtain the plate needed to free a pot.
        if (not can_P_me and not has_non_sh_empty and n_act and empty_sh
                and not sh_plates and obs["players"][self.ot_role]["inventory"] != 5):
            if my_inv == 1 and my_valid[kc.ACT_PICK_PLATE_PILE]:
                return kc.ACT_PICK_PLATE_PILE
            if my_inv == 5 and my_valid[kc.ACT_DROP_HANDOFF_PLATE]:
                return kc.ACT_DROP_HANDOFF_PLATE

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

    def resolve_standoff(self, obs, geo, tracker, action):
        """Break repeated synchronized collisions without interrupting cooking."""
        me, partner = obs["players"][self.role], obs["players"][self.ot_role]
        p,q = tuple(me["position"]),tuple(partner["position"])
        key = p,q,me["inventory"],partner["inventory"]
        if key != self.standoff_key:
            self.standoff_key = key
            self.standoff_steps = self.collisions = 0
        else:
            self.standoff_steps += 1
            if action < 4:
                dx,dy = DIRS[action]
                if (p[0]+dx,p[1]+dy) in geo.cell_to_id:
                    self.collisions += 1
        # Do not attract a hungry partner into a blind alley by caching a
        # spare onion behind us. They would have to walk through us to take it.
        u = geo.cell_to_id[p]
        if (action == 5 and me["inventory"] == 3 and geo.degree_py[u] == 1
                and geo.num_comps == 1 and geo.d_O_py[u] <= 1):
            dx,dy = DIRS[me["direction"]]
            x,y = p[0]+dx,p[1]+dy
            if obs["objects"][y][x] == 2 and geo.dist_py[u][geo.cell_to_id[q]] <= 3:
                escape,_ = geo.neighbors[u][0]
                tracker.last_my_action = escape
                return escape
        if self.standoff_steps < 3 or self.collisions < 2 or action == 5:
            return action
        if abs(p[0]-q[0])+abs(p[1]-q[1]) == 2:
            # Holding still over the next attempted move shifts the phase of
            # two agents repeatedly moving into the same empty tile.
            if self.standoff_steps % 5 in (3,4):
                tracker.last_my_action = 4
                return 4
        elif self.standoff_steps % 5 == 3 and geo.dist_py[geo.cell_to_id[p]][geo.cell_to_id[q]] == 1:
            alt = geo.yield_step(p,q,force_move=True,avoid_traps=True)
            if alt != 4:
                tracker.last_my_action = alt
                tracker.detour_timer = 3
                return alt
        return action

    def _finish_orders(self, obs, geo, inv, valid, targets):
        """Spend the last cooking cycle on soups that can still reach a goal."""
        if valid[kc.ACT_DELIVER_SOUP]:
            return kc.ACT_DELIVER_SOUP
        players = obs["players"]
        other = players[self.ot_role]["inventory"]
        u = geo.cell_to_id[tuple(players[self.role]["position"])]
        if inv == 1 and valid[kc.ACT_PICK_SOUP_CNT] and geo.d_X_py[u] < INF:
            return kc.ACT_PICK_SOUP_CNT
        timers = obs["pot_timers"]
        active = sum(timers[y][x] <= min(20, obs["remaining"] - 3) for x, y in geo.pots)
        if not active:
            return None
        if inv == 5 and valid[kc.ACT_SCOOP_POT_A]:
            return kc.ACT_SCOOP_POT_A
        if other == 5 and active == 1:
            return None
        supplier = geo.d_P_py[u] >= INF
        if supplier:
            if any(obs["objects"][y][x] == 5 for x, y in geo.shared_counters):
                return None
            if inv == 5 and valid[kc.ACT_DROP_HANDOFF_PLATE]:
                return kc.ACT_DROP_HANDOFF_PLATE
        if inv == 1:
            plates = [a for a in (kc.ACT_PICK_PLATE_CNT, kc.ACT_PICK_PLATE_PILE)
                      if valid[a] and not (supplier and a == kc.ACT_PICK_PLATE_CNT)]
            if plates:
                return min(plates, key=lambda a: geo.dist_to_wall_py[targets[a][0]][u])
        if inv == 3 and valid[kc.ACT_DROP_CLEAR]:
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
                      lg_cross_ens=None, batch_routes=None):
        """Return primitive action in {0..5}."""
        self.step_count += 1
        ot = obs["players"][self.ot_role]
        cur_pos = (ot["position"][0], ot["position"][1])
        cur_dir = int(ot["direction"])
        cur_inv = int(ot["inventory"])

        # A public reference may need all 400 ticks. For unseen geometry
        # check the first transition before paying for a simulated opening.
        if self.step_count == 1:
            # In disconnected kitchens the partner has so few legal paths that
            # a high walk-match rate alone does not distinguish policy styles.
            self.keep_tracking = geo.num_comps == 1
            if self.use_rollout and self.self_rollout:
                from route_policy import layout
                self.self_start_step = 1 if layout(MicroSim(obs, geo)) in self.routes else 2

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
                if self.prev_styles:
                    normal, eager = self.prev_styles
                    self.delivery_evidence += int(actual == eager) - int(actual == normal)
                if self.prev_pred_gr is not None:
                    hit_gr = 1.0 if actual == self.prev_pred_gr else 0.0
                    self.gr_raw_ema = 0.85 * self.gr_raw_ema + 0.15 * hit_gr
                    self.gr_raw_hits += int(hit_gr)
                    self.gr_raw_tot += 1
                    self.recent_matches.append(int(hit_gr))
                if self.prev_pred_cr is not None and self.prev_pred_gr is not None and self.prev_pred_cr != self.prev_pred_gr:
                    self.cr_match_ema = 0.75 * self.cr_match_ema + 0.25 * (1.0 if actual == self.prev_pred_cr else 0.0)
                    self.gr_match_ema = 0.75 * self.gr_match_ema + 0.25 * (1.0 if actual == self.prev_pred_gr else 0.0)

        # 2. Update partner predictors (exact twin check while in self_mode; greedy vs cross check for steps <= 40;
        #    always keep lightweight ot_tracker stats updated in Mode B/C for online partner-mode inference!)
        need_ot_eval = self.step_count <= 40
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

        if self.keep_tracking and not self.is_self_mode and self.step_count > 40:
            self.prev_pred_gr = _fast_greedy_action(obs, self.ot_role, geo)
        self.prev_styles = None
        if (not self.is_self_mode and self.keep_tracking and self.prev_pred_gr is not None
                and cur_inv == 1 and obs['players'][self.role]['inventory'] != 5):
            # Score two hypotheses only when the predictions discriminate.
            eager = _fast_greedy_action(obs, self.ot_role, geo, True)
            if eager != self.prev_pred_gr:
                self.prev_styles = (self.prev_pred_gr, eager)
                if self.delivery_evidence > 0:
                    self.prev_pred_gr = eager
        self.prev_ot_pos = cur_pos
        self.prev_ot_dir = cur_dir
        self.prev_ot_inv = cur_inv

        # Once per opening, try to join a public or synthetic trajectory.
        if self.is_self_mode:
            if self.use_rollout and self.self_rollout and self.step_count == self.self_start_step:
                from route_policy import LayoutPlan, connect, layout
                sim = MicroSim(obs, geo)
                key = layout(sim)
                route = self.routes.get(key)
                if route is None:
                    if key not in self.shared_chunk_cache:
                        self.shared_chunk_cache[key] = LayoutPlan(
                            geo, self.actors_self, self.self_chunk_len, self.self_lookahead, self.self_samples)
                    self.layout_plan = self.shared_chunk_cache[key]
                    route = self.layout_plan.starts, self.layout_plan.segment(0)
                entry = connect(sim, *route)
                if entry:
                    plan, self.reverse = entry
                    self.self_plan = plan
                    self.self_plan_idx = 1
                    a_me, a_ot = plan[0][self.role], plan[0][self.ot_role]
                    my_tracker.last_my_action = a_me
                    self.ot_tracker.last_my_action = a_ot
                    self.prev_pred_self = a_ot
                    return a_me

            if lg_os is not None:
                self.prev_pred_self = kc.execute_macro_action(
                    int(np.argmax(lg_os)), obs, self.ot_role, tg_ot, geo, pot_ot, self.ot_tracker, None)
            return kc.execute_macro_action(int(np.argmax(lg_self)), obs, self.role,
                                           my_tg, geo, my_pot, my_tracker, None)

        # 4. Cross-Play Anti-Deadlock + Ready-Pot Rescue + Abandoned-Bridge Guards!
        # Online adaptive right-of-way: yield immediately against non-yielding partners (greedy / stubborn / slow MLP),
        # while keeping asymmetric role priority against polite partners that DO yield to role=0 (prevents mutual-yield dance!).
        ot_idle_r = my_tracker.ot_idle_steps / max(my_tracker.steps, 1)
        polite_cross = self.partner_is_greedy or (self.step_count >= 16 and ot_idle_r >= 0.35)
        my_inv = int(obs["players"][self.role]["inventory"])
        guard_ma = None
        if obs["remaining"] <= 22:
            guard_ma = self._finish_orders(obs, geo, my_inv, my_valid, my_tg)
        if guard_ma is None:
            guard_ma = self._check_handoff_anti_deadlock(obs, geo, my_inv, my_valid)
        if guard_ma is None:
            guard_ma = self._check_cross_rescue_and_bridge(obs, geo, my_inv, my_valid)
        if guard_ma is not None:
            return kc.execute_macro_action(guard_ma, obs, self.role, my_tg, geo, my_pot, my_tracker, rng_live, is_cross=polite_cross)

        # Reuse up to 11 verified moves. A short cooldown allows a few
        # corrections on misses, with a hard per-episode cap even under noise.
        if (self.use_rollout and self.cross_rollout and self._infer_partner_mode(my_tracker) == "greedy"
                and geo.num_comps == 1):
            can_search = self.searches_left > 0 and self.step_count >= self.next_search
            if self.response or can_search:
                sim = MicroSim(obs, geo)
                if self.response and self.response[0][0] != sim.state_key():
                    self.response.clear()
                if not self.response and can_search:
                    from response_search import route
                    prior = my_tg.get(int(np.argmax(lg_cross)), (None, False))[0]
                    # Deduplicate identical inputs only within this act_batch.
                    eager = self.delivery_evidence > 0
                    key = (geo, self.role, sim.state_key(), prior, eager)
                    if batch_routes is None:
                        batch_routes = {}
                    if key not in batch_routes:
                        batch_routes[key] = route(sim, self.role, prior, width=11, horizon=self.horizon,
                                                  delivery=eager)[:11]
                    self.response.extend(batch_routes[key])
                    self.searches_left -= 1
                    self.next_search = self.step_count + 4
                if self.response:
                    action = self.response.popleft()[1]
                    my_tracker.last_my_action = action
                    return action

        # Fall back to the batched actor or ensemble without more simulation.
        lg_use = lg_cross_ens if lg_cross_ens is not None else lg_cross
        if self.disable_conn_bridge:
            v_nb = my_valid.copy()
            if my_inv == 3 and (v_nb[kc.ACT_PUT_POT_A] or v_nb[kc.ACT_PUT_POT_B]):
                v_nb[kc.ACT_DROP_HANDOFF_POT] = False
            if my_inv == 5 and (v_nb[kc.ACT_SCOOP_POT_A] or v_nb[kc.ACT_SCOOP_POT_B]):
                v_nb[kc.ACT_DROP_HANDOFF_PLATE] = False
            lg_use = np.where(v_nb, lg_use, -1e9)
        return kc.execute_macro_action(int(np.argmax(lg_use)), obs, self.role, my_tg, geo,
                                       my_pot, my_tracker, rng_live, is_cross=polite_cross)
