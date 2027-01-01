"""Map-agnostic geometric analyzer, partner-aware low-level navigator,
semantic macro-action executor, and relational feature extractor for LAB4 Overcooked.

Pure NumPy + Python stdlib only (zero JAX/PyTorch dependency at inference time).
"""
from collections import deque
import hashlib
import json
import numpy as np

DIRS = ((0, -1), (0, 1), (1, 0), (-1, 0))  # 0:up, 1:down, 2:right, 3:left
INF = 999

# 16 semantic macro-actions
ACT_PICK_ONION_PILE = 0
ACT_PICK_ONION_CNT = 1
ACT_PICK_PLATE_PILE = 2
ACT_PICK_PLATE_CNT = 3
ACT_PICK_SOUP_CNT = 4
ACT_PUT_POT_A = 5
ACT_PUT_POT_B = 6
ACT_DROP_HANDOFF_POT = 7
ACT_DROP_CLEAR = 8
ACT_SCOOP_POT_A = 9
ACT_SCOOP_POT_B = 10
ACT_DROP_HANDOFF_PLATE = 11
ACT_DELIVER_SOUP = 12
ACT_DROP_HANDOFF_SOUP = 13
ACT_STAGE_POT = 14
ACT_YIELD_WAIT = 15
NUM_MACRO_ACTIONS = 16
OBS_DIM = 128


def static_map_key(walls_arr, objects_arr):
    """Fast deterministic key from visible static geometry only."""
    h, w = walls_arr.shape
    static = np.where(np.isin(objects_arr, (4, 6, 7, 8)), objects_arr, walls_arr)
    return (h, w, static.tobytes())


class MapGeo:
    """Precomputed static shortest-path & handoff/bridge geometry for any map layout."""

    def __init__(self, walls_arr, objects_arr):
        self.h, self.w = walls_arr.shape
        self.walls = np.asarray(walls_arr, dtype=np.uint8)
        self.walls_py = self.walls.tolist()
        self.floor_cells = []
        self.cell_to_id = {}
        self.onion_piles = []
        self.plate_piles = []
        self.pots = []
        self.goals = []
        self.counters = []

        for y in range(self.h):
            for x in range(self.w):
                if self.walls[y, x] == 0:
                    idx = len(self.floor_cells)
                    self.floor_cells.append((x, y))
                    self.cell_to_id[(x, y)] = idx
                else:
                    obj = int(objects_arr[y, x])
                    if obj == 4:
                        self.onion_piles.append((x, y))
                    elif obj == 6:
                        self.plate_piles.append((x, y))
                    elif obj == 8:
                        self.pots.append((x, y))
                    elif obj == 7:
                        self.goals.append((x, y))
                    else:
                        # Regular counter (currently empty=2 or holding loose item 3/5/9)
                        self.counters.append((x, y))

        n = len(self.floor_cells)
        self.n_floor = n
        self.neighbors = [[] for _ in range(n)]
        for u, (x, y) in enumerate(self.floor_cells):
            for a, (dx, dy) in enumerate(DIRS):
                nb = (x + dx, y + dy)
                v = self.cell_to_id.get(nb)
                if v is not None:
                    self.neighbors[u].append((a, v))

        # All-pairs shortest walk distances on walkable floor
        self.dist = np.full((n, n), INF, dtype=np.int16)
        self.comp = np.full(n, -1, dtype=np.int8)
        comp_id = 0
        for s in range(n):
            if self.comp[s] == -1:
                self.comp[s] = comp_id
                q = deque([s])
                self.dist[s, s] = 0
                while q:
                    u = q.popleft()
                    du = self.dist[s, u]
                    for _, v in self.neighbors[u]:
                        if self.dist[s, v] == INF:
                            self.dist[s, v] = du + 1
                            self.comp[v] = comp_id
                            q.append(v)
                comp_id += 1
            else:
                q = deque([s])
                self.dist[s, s] = 0
                while q:
                    u = q.popleft()
                    du = self.dist[s, u]
                    for _, v in self.neighbors[u]:
                        if self.dist[s, v] == INF:
                            self.dist[s, v] = du + 1
                            q.append(v)

        self.num_comps = comp_id

        # Adjacent stand cells (floor_id, face_dir) for every non-floor cell
        self.adj = {}
        for y in range(self.h):
            for x in range(self.w):
                if self.walls[y, x]:
                    lst = []
                    for a, (dx, dy) in enumerate(DIRS):
                        # Stand at (x - dx, y - dy) and face a -> looks at (x, y)
                        u = self.cell_to_id.get((x - dx, y - dy))
                        if u is not None:
                            lst.append((u, a))
                    self.adj[(x, y)] = lst

        # Filter counters to only interactable counters (adjacent to >= 1 floor cell)
        self.counters = [c for c in self.counters if len(self.adj[c]) > 0]

        # Precompute O(1) distance vector from every floor cell u to every interactable wall/station cell!
        self.dist_to_wall = {}
        self.dist_to_wall_py = {}
        for cell, adj_list in self.adj.items():
            if adj_list:
                arr = np.minimum.reduce([self.dist[:, u] for u, _ in adj_list])
                self.dist_to_wall[cell] = arr
                self.dist_to_wall_py[cell] = arr.tolist()

        # Distance from each floor cell u to interact with target set (walk steps only)
        self.d_O = self._dist_to_targets(self.onion_piles)
        self.d_B = self._dist_to_targets(self.plate_piles)
        self.d_X = self._dist_to_targets(self.goals)
        self.d_P_each = [self._dist_to_targets([p]) for p in self.pots]
        self.d_P = self._dist_to_targets(self.pots)
        # Native Python int-list mirrors for 5x faster scalar indexing inside hot loops
        self.dist_py = self.dist.tolist()
        self.comp_py = self.comp.tolist()
        self.d_O_py = self.d_O.tolist()
        self.d_B_py = self.d_B.tolist()
        self.d_X_py = self.d_X.tolist()
        self.d_P_py = self.d_P.tolist()
        self.d_P_each_py = [a.tolist() for a in self.d_P_each]
        self._direct_bfs_cache = {}
        self._avoid_bfs_cache = {}

        # Counter metadata: shared counters (disconnected maps) & bridge counters (connected maps)
        self.shared_counters = []
        self.bridge_counters = []
        self.counter_comps = {}
        # For each counter c and each component cid, min walk dist from adj(c) in cid to P/X/O/B
        self.counter_side_dP = {}
        self.counter_side_dX = {}
        self.counter_side_dP_each = {}

        for c in self.counters:
            adj_u = [u for u, _ in self.adj[c]]
            comps = sorted({self.comp_py[u] for u in adj_u})
            self.counter_comps[c] = comps
            if len(comps) >= 2:
                self.shared_counters.append(c)
            # Check if bridge counter (connects two sides >= 4 walk steps apart in same component!)
            if len(adj_u) >= 2:
                max_sep = 0
                for i in range(len(adj_u)):
                    row_i = self.dist_py[adj_u[i]]
                    for j in range(i + 1, len(adj_u)):
                        d_ij = row_i[adj_u[j]]
                        if d_ij < INF and d_ij > max_sep:
                            max_sep = d_ij
                if max_sep >= 4:
                    self.bridge_counters.append(c)

            for cid in comps:
                us = [u for u in adj_u if self.comp_py[u] == cid]
                self.counter_side_dP[(c, cid)] = min(self.d_P_py[u] for u in us)
                self.counter_side_dX[(c, cid)] = min(self.d_X_py[u] for u in us)
                self.counter_side_dP_each[(c, cid)] = tuple(
                    min(self.d_P_each_py[k][u] for u in us) for k in range(len(self.pots))
                )

        self.shared_set = frozenset(self.shared_counters)
        self.bridge_set = frozenset(self.bridge_counters)
        self.counters_meta = tuple(
            (c, c[0], c[1], c in self.shared_set, c in self.bridge_set, self.dist_to_wall_py[c])
            for c in self.counters
        )
        self.adj_by_comp = {}
        for cell, lst in self.adj.items():
            if lst:
                for cid in range(self.num_comps):
                    self.adj_by_comp[(cell, cid)] = tuple(u for u, _ in lst if self.comp_py[u] == cid)
        self.pot_adj_dX = {}
        for k, p in enumerate(self.pots):
            for cid in range(self.num_comps):
                us = self.adj_by_comp.get((p, cid), ())
                self.pot_adj_dX[(k, cid)] = min((self.d_X_py[u] for u in us), default=INF)
        self.single_stand = {}
        for cell in self.onion_piles + self.plate_piles + self.goals:
            for cid in range(self.num_comps):
                us = self.adj_by_comp.get((cell, cid), ())
                self.single_stand[(cell, cid)] = us[0] if len(us) == 1 else -1

        # Precompute static per-floor-cell bridge geometry for O(1) lookup inside extract_state_and_targets!
        self.bridge_geom = {}
        n_pots = len(self.pots)
        for c in self.bridge_counters:
            adj_u = tuple(u for u, _ in self.adj[c])
            d_wall = self.dist_to_wall_py[c]
            arr_bg = [None] * n
            for um in range(n):
                dm = d_wall[um]
                if dm >= INF:
                    continue
                row_u = self.dist_py[um]
                near_u = tuple(u for u in adj_u if row_u[u] <= dm + 2)
                opp_u = tuple(u for u in adj_u if row_u[u] >= dm + 3)
                if not near_u or not opp_u:
                    allow_O = True
                    allow_S = True
                    allow_B_each = (True,) * n_pots
                    allow_B_any = True
                else:
                    allow_O = min(self.d_P_py[u] for u in near_u) < min(self.d_P_py[u] for u in opp_u)
                    allow_S = min(self.d_X_py[u] for u in near_u) <= min(self.d_X_py[u] for u in opp_u)
                    allow_B_each = tuple(
                        min(self.d_P_each_py[k][u] + self.d_X_py[u] for u in near_u)
                        < min(self.d_P_each_py[k][u] + self.d_X_py[u] for u in opp_u)
                        for k in range(n_pots)
                    )
                    allow_B_any = (
                        min(self.d_P_py[u] + self.d_X_py[u] for u in near_u)
                        < min(self.d_P_py[u] + self.d_X_py[u] for u in opp_u)
                    )
                if opp_u:
                    opp_dP_any = min(self.d_P_py[u] for u in opp_u)
                    opp_dX = min(self.d_X_py[u] for u in opp_u)
                    opp_dP_each = tuple(min(self.d_P_each_py[k][u] for u in opp_u) for k in range(n_pots))
                    my_d_opp = min(row_u[u] for u in opp_u)
                    my_d_opp0 = row_u[opp_u[0]]
                else:
                    opp_dP_any = INF
                    opp_dX = INF
                    opp_dP_each = ()
                    my_d_opp = INF
                    my_d_opp0 = INF
                arr_bg[um] = (dm, allow_O, allow_B_each, allow_B_any, allow_S, opp_u, opp_dP_any, opp_dX, opp_dP_each, my_d_opp, my_d_opp0)
            self.bridge_geom[c] = arr_bg

        # For each floor cell, degree (number of walkable neighbors) for yield/anti-blocking
        self.degree = np.array([len(nb) for nb in self.neighbors], dtype=np.int8)
        self.degree_py = self.degree.tolist()

        # Static structural room loop costs per connected component:
        #   room_OP[cid]  : min walk dist between an onion pile and a pot in component cid
        #   room_BPX[cid] : min walk dist (plate pile -> pot) + (pot -> goal X) in component cid
        self.room_OP = {}
        self.room_BPX = {}
        for cid in range(self.num_comps):
            us_c = [u for u in range(n) if int(self.comp[u]) == cid]
            best_op = INF
            best_bpx = INF
            for k, p in enumerate(self.pots):
                p_us = [u for u, _ in self.adj.get(p, ()) if int(self.comp[u]) == cid]
                if not p_us:
                    continue
                d_po = min(int(self.d_O[u]) for u in p_us)
                d_pb = min(int(self.d_B[u]) for u in p_us)
                d_px = min(int(self.d_X[u]) for u in p_us)
                if d_po < best_op:
                    best_op = d_po
                if d_pb < INF and d_px < INF and (d_pb + d_px) < best_bpx:
                    best_bpx = d_pb + d_px
            self.room_OP[cid] = best_op
            self.room_BPX[cid] = best_bpx

    def _dist_to_targets(self, targets):
        out = np.full(self.n_floor, INF, dtype=np.int16)
        for t in targets:
            for u, _ in self.adj.get(t, ()):
                out = np.minimum(out, self.dist[:, u])
        return out

    def dist_to_cell(self, u, target):
        vec = self.dist_to_wall_py.get(target)
        return vec[u] if vec is not None else INF

    def step_toward(self, my_pos, my_dir, other_pos, other_prev_pos, target,
                    want_interact=True, my_stuck=0, other_stuck=0,
                    my_inv=1, other_inv=1, role=0, rng=None,
                    last_failed_cell=None, detour_timer=0, osc_count=0, is_cross=False):
        """Partner-aware, turn-optimal, deadlock-free low-level navigation toward target cell."""
        u0 = self.cell_to_id[my_pos]
        uo = self.cell_to_id[other_pos]
        adj = self.adj.get(target)
        if not adj:
            return 4, 0

        # 1. Already adjacent to target!
        for v, req_dir in adj:
            if v == u0:
                if want_interact:
                    return (5 if my_dir == req_dir else req_dir), 0
                else:
                    return (req_dir if my_dir != req_dir else 4), 0

        # Asymmetric neighbor preference by role (+ flip on oscillation!) to prevent side-by-side dances!
        flip = ((role + osc_count) % 2 == 1)

        # 2. Compute shortest path avoiding partner (O(1) cached BFS for both direct & single-partner-avoid!).
        manhattan_ot = abs(my_pos[0] - other_pos[0]) + abs(my_pos[1] - other_pos[1])
        in_open_far = (manhattan_ot >= 3 and self.degree_py[u0] >= 3 and self.degree_py[uo] >= 3 and other_stuck < 2)
        uf = None
        if my_stuck >= 1 and last_failed_cell is not None:
            uf = self.cell_to_id.get(last_failed_cell)

        d_key = (u0, target, flip)
        d_res = self._direct_bfs_cache.get(d_key)
        if d_res is None:
            d_res = self._bfs_first_action(u0, adj, blocked_set=None, flip_order=flip)
            self._direct_bfs_cache[d_key] = d_res
        a_direct, cost_direct = d_res

        has_block = (not in_open_far) or (uf is not None)
        if has_block:
            if uf is None or uf == uo:
                a_key = (u0, target, uo, flip)
                a_res = self._avoid_bfs_cache.get(a_key)
                if a_res is None:
                    a_res = self._bfs_first_action(u0, adj, blocked_set={uo}, flip_order=flip)
                    self._avoid_bfs_cache[a_key] = a_res
                a_avoid, cost_avoid = a_res
            else:
                bset = {uf} if in_open_far else {uo, uf}
                a_avoid, cost_avoid = self._bfs_first_action(u0, adj, blocked_set=bset, flip_order=flip)
        else:
            a_avoid, cost_avoid = a_direct, cost_direct

        if a_direct == 4 and a_avoid == 4:
            return 4, 0

        # If oscillating (2-step ping-pong detected!), break symmetry decisively!
        if osc_count >= 1:
            if role == 1 or osc_count >= 2:
                if a_avoid != 4:
                    return a_avoid, 6
                return self.yield_step(my_pos, other_pos, target=target, rng=rng, force_move=True, avoid_traps=is_cross), 4
            return 4, 0

        # If currently committed to a ring/corridor detour, stick with a_avoid!
        if detour_timer > 0 and a_avoid != 4:
            return a_avoid, detour_timer - 1

        # If partner is frozen/stuck in a 1-tile ring or corridor, immediately detour around the other side!
        if has_block and a_avoid != 4 and (other_stuck >= 2 and (a_direct == 4 or cost_avoid < INF)):
            if cost_avoid <= cost_direct + 12:
                return a_avoid, 8 if cost_avoid > cost_direct else 0

        # Prefer clean detour around partner if it costs <= +4 extra steps
        if has_block and a_avoid != 4 and (a_direct == 4 or cost_avoid <= cost_direct + 4):
            commit = 2 if (cost_avoid > cost_direct and manhattan_ot <= 2) else 0
            return a_avoid, commit

        # Direct path is much shorter. Check what cell a_direct steps into:
        dx, dy = DIRS[a_direct]
        next_pos = (my_pos[0] + dx, my_pos[1] + dy)

        def _inv_prio(inv):
            return {9: 4, 5: 3, 3: 2, 1: 1}.get(inv, 0)

        if is_cross:
            # In Cross-Play, yield/detour immediately when an alternate detour exists (ring/open) or in compact
            # kitchens (n_floor <= 10, e.g. cramped_room), but keep step-0 priority in long 1-tile doorways!
            if a_avoid != 4 or self.n_floor <= 10:
                we_have_prio = (my_inv == 9 and other_inv == 1)
            else:
                my_prio = (_inv_prio(my_inv), 1 - role)
                ot_prio = (_inv_prio(other_inv), role)
                we_have_prio = my_prio > ot_prio
        else:
            my_prio = (_inv_prio(my_inv), 1 - role)
            ot_prio = (_inv_prio(other_inv), role)
            we_have_prio = my_prio > ot_prio

        # Case A: 2-tile simultaneous collision (proactive 1-step partner motion prediction OR post-bounce!)
        if next_pos != other_pos:
            # Proactive: if partner just moved toward next_pos (predicting head-on collision!) and we yield prio
            if other_prev_pos is not None and manhattan_ot == 2 and not we_have_prio:
                pred_ot = (2 * other_pos[0] - other_prev_pos[0], 2 * other_pos[1] - other_prev_pos[1])
                if pred_ot == next_pos:
                    if a_avoid != 4 and cost_avoid <= cost_direct + 3:
                        return a_avoid, 2
                    return 4, 0
            if my_stuck >= 1 and last_failed_cell == next_pos:
                if not we_have_prio:
                    if a_avoid != 4:
                        return a_avoid, 4
                    return 4, 0
                elif my_stuck >= 2:
                    if a_avoid != 4:
                        return a_avoid, 5
                    return self.yield_step(my_pos, other_pos, target=target, rng=rng, force_move=True, avoid_traps=is_cross), 3
            return a_direct, 0

        # Case B: 1-tile adjacency (next_pos == other_pos)!
        if my_stuck == 0 and other_prev_pos is not None:
            odx = other_pos[0] - other_prev_pos[0]
            ody = other_pos[1] - other_prev_pos[1]
            if (odx, ody) == (dx, dy):
                return a_direct, 0

        should_yield = (not we_have_prio) or (other_stuck >= (2 if is_cross else 3)) or (my_stuck >= (1 if is_cross else 2))
        if should_yield:
            if a_avoid != 4:
                return a_avoid, 6
            return self.yield_step(my_pos, other_pos, target=target, rng=rng, force_move=True, avoid_traps=is_cross), 3

        return (a_direct if my_stuck == 0 else 4), 0

    def _bfs_first_action(self, u0, adj_targets, blocked_set=None, flip_order=False):
        """Find first action minimizing (walk_steps + turn_penalty) to adj_targets."""
        target_dir_map = {}
        for v, req_dir in adj_targets:
            target_dir_map.setdefault(v, []).append(req_dir)

        dist = {u0: 0}
        first_act = {u0: 4}
        q = deque([u0])
        best_cost = INF
        best_act = 4

        while q:
            u = q.popleft()
            du = dist[u]
            if du >= best_cost:
                break
            nbs = self.neighbors[u]
            if flip_order:
                nbs = reversed(nbs)
            for a, v in nbs:
                if blocked_set is not None and v in blocked_set:
                    continue
                nd = du + 1
                fa = a if u == u0 else first_act[u]
                if v in target_dir_map:
                    tc = 0 if a in target_dir_map[v] else 1
                    tot = nd + tc
                    if tot < best_cost:
                        best_cost = tot
                        best_act = fa
                if v not in dist:
                    dist[v] = nd
                    first_act[v] = fa
                    q.append(v)
        return best_act, best_cost

    def yield_step(self, my_pos, other_pos, target=None, rng=None, force_move=False, banned_cell=None,
                   avoid_traps=False):
        """Move to a safe adjacent cell that clears the corridor for partner."""
        u0 = self.cell_to_id[my_pos]
        uo = self.cell_to_id[other_pos]
        u_ban = self.cell_to_id.get(banned_cell) if banned_cell is not None else None
        cands = []
        for a, v in self.neighbors[u0]:
            if v == uo or (u_ban is not None and v == u_ban):
                continue
            # Prefer cells with higher degree (side alcoves / open room), farther from partner
            d_ot = int(self.dist[v, uo])
            d_tg = self.dist_to_cell(v, target) if target is not None else 0
            score = (int(self.degree[v]) * 1.5 + d_ot * 1.2 - 0.15 * d_tg)
            if avoid_traps and self.degree_py[u0] >= 3 and self.degree_py[v] == 2:
                # A side corridor can look spacious at the junction but end
                # one step later. Avoid yielding into a trap a partner can seal.
                prev, cur = u0, v
                while self.degree_py[cur] == 2:
                    left, right = self.neighbors[cur]
                    nxt = left[1] if left[1] != prev else right[1]
                    prev, cur = cur, nxt
                    if cur == u0:
                        break
                if self.degree_py[cur] == 1:
                    score -= 6.0
            if rng is not None:
                score += float(rng.uniform(-0.05, 0.05))
            cands.append((score, a))
        if not cands:
            return 4
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0][1] if (force_move or cands[0][0] > 0) else 4


_GEO_CACHE = {}


def get_map_geo(walls_arr, objects_arr):
    key = static_map_key(walls_arr, objects_arr)
    geo = _GEO_CACHE.get(key)
    if geo is None:
        geo = MapGeo(walls_arr, objects_arr)
        if len(_GEO_CACHE) > 256:
            _GEO_CACHE.clear()
        _GEO_CACHE[key] = geo
    return geo


class EpisodeTracker:
    """Tracks per-episode history & online partner behavior statistics for one agent."""

    def __init__(self, role):
        self.role = role
        self.reset()

    def reset(self):
        self.prev_my_pos = None
        self.prev_other_pos = None
        self.prev_other_inv = 1
        self.prev_other_dists = None  # (dO, dB, dP, dX)
        self.my_stuck = 0
        self.other_stuck = 0
        self.last_my_action = 4
        self.last_failed_cell = None
        self.detour_timer = 0
        self.wait_break = 0
        self.last_target_cell = None
        self.prev_my_inv = 1
        self.pos_hist = deque(maxlen=12)
        self.osc_count = 0
        # Online EMA partner statistics (for real-time cross-play adaptation!)
        self.steps = 0
        self.ot_onion_steps = 0.0
        self.ot_plate_steps = 0.0
        self.ot_soup_steps = 0.0
        self.ot_idle_steps = 0.0
        self.ot_move_ema = 0.5
        self.ot_delta_ema = np.zeros(4, dtype=np.float32)  # toward O, B, P, X

    def update(self, geo, obs):
        me = obs["players"][self.role]
        ot = obs["players"][1 - self.role]
        my_pos = tuple(me["position"])
        ot_pos = tuple(ot["position"])
        ot_inv = int(ot["inventory"])
        uo = geo.cell_to_id[ot_pos]
        cur_d = (
            min(geo.d_O_py[uo], 20),
            min(geo.d_B_py[uo], 20),
            min(geo.d_P_py[uo], 20),
            min(geo.d_X_py[uo], 20),
        )

        if self.prev_my_pos is not None:
            if my_pos == self.prev_my_pos and self.last_my_action < 4:
                dx, dy = DIRS[self.last_my_action]
                tx, ty = my_pos[0] + dx, my_pos[1] + dy
                # Only count as collision-stuck if target cell is walkable (not an intentional turn into wall!)
                if 0 <= tx < geo.w and 0 <= ty < geo.h and geo.walls_py[ty][tx] == 0:
                    self.my_stuck = min(self.my_stuck + 1, 10)
                    self.last_failed_cell = (tx, ty)
                else:
                    self.my_stuck = 0
                    self.last_failed_cell = None
            else:
                self.my_stuck = 0
                self.last_failed_cell = None

        ot_moved = 0.0
        ot_interacted = 0.0
        if self.prev_other_pos is not None:
            if ot_pos != self.prev_other_pos:
                ot_moved = 1.0
                self.other_stuck = 0
            else:
                if ot_inv != self.prev_other_inv:
                    ot_interacted = 1.0
                    self.other_stuck = 0
                else:
                    self.other_stuck = min(self.other_stuck + 1, 10)
            pd = self.prev_other_dists
            ema = self.ot_delta_ema
            for k_d in range(4):
                dv = float(pd[k_d] - cur_d[k_d])
                if dv > 1.0:
                    dv = 1.0
                elif dv < -1.0:
                    dv = -1.0
                ema[k_d] = 0.7 * ema[k_d] + 0.3 * dv
            self.ot_move_ema = 0.9 * self.ot_move_ema + 0.1 * ot_moved

        self.steps += 1
        if ot_inv == 3:
            self.ot_onion_steps += 1.0
        elif ot_inv == 5:
            self.ot_plate_steps += 1.0
        elif ot_inv == 9:
            self.ot_soup_steps += 1.0
        if ot_moved == 0.0 and ot_interacted == 0.0:
            self.ot_idle_steps += 1.0

        prev_ot_pos = self.prev_other_pos
        self.prev_my_pos = my_pos
        self.prev_other_pos = ot_pos
        self.prev_other_inv = ot_inv
        self.prev_other_dists = cur_d
        # Track 2-step oscillation (A-B-A-B) OR general period-k navigation limit cycle (<=5 cells over 12 steps)
        my_inv = int(me["inventory"])
        if my_inv != self.prev_my_inv:
            self.detour_timer = 0
            self.wait_break = 0
            self.osc_count = 0
            self.prev_my_inv = my_inv
        self.pos_hist.append((my_pos, my_inv))
        is_osc = False
        if len(self.pos_hist) >= 4:
            tail4 = list(self.pos_hist)[-4:]
            invs4 = {iv for _, iv in tail4}
            poss4 = [p for p, _ in tail4]
            if len(invs4) == 1 and poss4[0] == poss4[2] and poss4[1] == poss4[3] and poss4[0] != poss4[1]:
                is_osc = True
        if not is_osc and len(self.pos_hist) == 12:
            invs12 = {iv for _, iv in self.pos_hist}
            uniq_pos = {p for p, _ in self.pos_hist}
            if len(invs12) == 1 and 2 <= len(uniq_pos) <= 5:
                is_osc = True
        if is_osc:
            self.osc_count = min(self.osc_count + 1, 8)
        else:
            self.osc_count = 0
        return prev_ot_pos, ot_moved, ot_interacted


def extract_state_and_targets(obs, role, tracker=None, geo=None, is_cross=False):
    """Build (features[128], valid_mask[16], action_targets_dict, geo, prev_ot_pos)."""
    objects_raw = obs["objects"]
    timers_raw = obs["pot_timers"]
    if geo is None:
        walls_raw = obs["walls"]
        walls = walls_raw if isinstance(walls_raw, np.ndarray) else np.asarray(walls_raw, dtype=np.uint8)
        obj_np = objects_raw if isinstance(objects_raw, np.ndarray) else np.asarray(objects_raw, dtype=np.uint8)
        geo = get_map_geo(walls, obj_np)
    objects = objects_raw.tolist() if isinstance(objects_raw, np.ndarray) else objects_raw
    timers = timers_raw.tolist() if isinstance(timers_raw, np.ndarray) else timers_raw

    if tracker is not None:
        prev_ot_pos, ot_moved, ot_interacted = tracker.update(geo, obs)
        my_stuck = tracker.my_stuck
        ot_stuck = tracker.other_stuck
    else:
        prev_ot_pos, ot_moved, ot_interacted = None, 0.0, 0.0
        my_stuck, ot_stuck = 0, 0

    players = obs["players"]
    me = players[role]
    ot = players[1 - role]
    mp_raw = me["position"]
    op_raw = ot["position"]
    my_pos = (mp_raw[0], mp_raw[1])
    ot_pos = (op_raw[0], op_raw[1])
    my_inv = int(me["inventory"])
    ot_inv = int(ot["inventory"])
    rem = int(obs["remaining"])

    cell_to_id = geo.cell_to_id
    um = cell_to_id[my_pos]
    uo = cell_to_id[ot_pos]
    comp_py = geo.comp_py
    my_comp = comp_py[um]
    ot_comp = comp_py[uo]
    same_comp = (my_comp == ot_comp)
    dist_um = geo.dist_py[um]
    dist_uo = geo.dist_py[uo]
    d_P_each_py = geo.d_P_each_py
    d_wall_py = geo.dist_to_wall_py
    side_dP_each = geo.counter_side_dP_each
    side_dX = geo.counter_side_dX

    # Categorize pots: unfilled (>20) and cooking/ready (<=20)
    unfilled_pots = []
    active_pots = []
    all_pot_info = []
    n_unfilled_all = 0
    n_cooking_all = 0
    n_ready_all = 0
    tot_need_all = 0
    pot_adj_dX = geo.pot_adj_dX
    for k, p in enumerate(geo.pots):
        st = timers[p[1]][p[0]]
        dpk = d_P_each_py[k]
        dm = dpk[um]
        do = dpk[uo]
        p_to_X = pot_adj_dX[(k, my_comp)]
        info = (st, dm, do, p, k, p_to_X)
        all_pot_info.append(info)
        if st > 20:
            n_unfilled_all += 1
            tot_need_all += (st - 20)
            if dm < INF:
                unfilled_pots.append(info)
        else:
            if st == 0:
                n_ready_all += 1
            else:
                n_cooking_all += 1
            if dm < INF:
                active_pots.append(info)

    # Check corridor blockage & partner-claim deconfliction for unfilled pots!
    n_unf_me = len(unfilled_pots)
    if n_unf_me >= 2:
        near_ot = same_comp and (abs(my_pos[0] - ot_pos[0]) + abs(my_pos[1] - ot_pos[1]) <= 2)
        avoid_cache = geo._avoid_bfs_cache
        def _unfilled_sort_key(info):
            st, dm, do, p, k, _ = info
            eff_d = dm
            if near_ot:
                ak = (um, p, uo, False)
                ar = avoid_cache.get(ak)
                if ar is None:
                    ar = geo._bfs_first_action(um, geo.adj[p], blocked_set={uo}, flip_order=False)
                    avoid_cache[ak] = ar
                c_av = ar[1]
                if c_av < INF and c_av >= dm + 6:
                    eff_d = c_av if c_av < dm + 10 else dm + 10
            claim_pen = 12.0 if (st == 21 and ot_inv == 3 and do < dm) else 0.0
            return (eff_d + 3.0 * (st - 21) + claim_pen, st, dm)
        unfilled_pots.sort(key=_unfilled_sort_key)

    # Sort active pots by earliest delivery completion time, deconflicting if partner holds plate & is closer!
    my_r_BPX_s = geo.room_BPX.get(my_comp, INF)
    if my_r_BPX_s > 25:
        my_r_BPX_s = 25
    ot_r_BPX_s = geo.room_BPX.get(ot_comp, INF)
    if ot_r_BPX_s > 25:
        ot_r_BPX_s = 25
    n_act_me = len(active_pots)
    if n_act_me >= 2:
        ot_pl_comp = (ot_inv == 5 and ot_r_BPX_s <= my_r_BPX_s + 1)
        def _active_sort_key(info):
            st, dm, do, p, k, p_to_X = info
            claim_pen = 12.0 if (ot_pl_comp and do < dm) else 0.0
            return ((st if st > dm else dm) + 0.35 * (p_to_X if p_to_X < 15 else 15) + claim_pen, st, dm)
        active_pots.sort(key=_active_sort_key)

    canon_pots = sorted(all_pot_info, key=lambda x: (0 if x[0] <= 20 else 1, x[0], x[1]))

    # Loose items on counters (single native-Python pass!)
    cnt_onions = []
    cnt_plates = []
    cnt_soups = []
    empty_counters = []
    sh_empty = []
    br_empty = []
    non_sh_empty = []
    shared_onions = 0
    shared_plates = 0
    empty_shared = 0
    for c, cx, cy, is_sh_c, is_br_c, _ in geo.counters_meta:
        obj = objects[cy][cx]
        is_sh = is_sh_c if (not same_comp) else is_br_c
        if obj == 2:
            empty_counters.append(c)
            if is_sh:
                empty_shared += 1
            if is_sh_c:
                sh_empty.append(c)
            if is_br_c:
                br_empty.append(c)
            if (not is_sh_c) and (not is_br_c):
                non_sh_empty.append(c)
        elif obj == 3:
            cnt_onions.append(c)
            if is_sh:
                shared_onions += 1
        elif obj == 5:
            cnt_plates.append(c)
            if is_sh:
                shared_plates += 1
        elif obj == 9:
            cnt_soups.append(c)

    # Identify unfilled pots (for onion handoff) and soonest active pot (for plate handoff)
    all_unfilled = [info for info in all_pot_info if info[0] > 20]
    if len(all_unfilled) >= 2:
        all_unfilled.sort(key=lambda x: (x[0], x[1] if x[1] < x[2] else x[2]))
    all_active = [info for info in all_pot_info if info[0] <= 20]
    if len(all_active) >= 2:
        all_active.sort(key=lambda x: (x[0], x[1] if x[1] < x[2] else x[2]))
    prio_unfilled_k = all_unfilled[0][4] if all_unfilled else (all_pot_info[0][4] if all_pot_info else None)
    prio_active_k = all_active[0][4] if all_active else prio_unfilled_k
    unf_ks = tuple(info[4] for info in all_unfilled)
    n_pots_tot = len(geo.pots)
    if len(unf_ks) == 0 or len(unf_ks) == n_pots_tot:
        d_P_unfill_py = geo.d_P_py
        unf_mode = 0  # all pots
    elif len(unf_ks) == 1:
        k_u0 = unf_ks[0]
        d_P_unfill_py = d_P_each_py[k_u0]
        unf_mode = 1
    else:
        d_P_unfill_py = None
        unf_mode = 2
    d_P_active_py = d_P_each_py[prio_active_k] if prio_active_k is not None else geo.d_P_py

    # Nearest piles (prefer pile whose stand cell isn't occupied by partner — strongly avoid frozen/stuck blocker!)
    single_stand = geo.single_stand
    pen_val = 8.0 if ot_stuck >= 2 else 1.0

    best_O_pile = None
    d_me_O = INF
    best_v = 1e9
    for c in geo.onion_piles:
        dm = d_wall_py[c][um]
        if dm < INF:
            v = dm + (pen_val if single_stand[(c, my_comp)] == uo else 0.0)
            if v < best_v:
                best_v = v; best_O_pile = c; d_me_O = v
    best_B_pile = None
    d_me_B = INF
    best_v = 1e9
    for c in geo.plate_piles:
        dm = d_wall_py[c][um]
        if dm < INF:
            v = dm + (pen_val if single_stand[(c, my_comp)] == uo else 0.0)
            if v < best_v:
                best_v = v; best_B_pile = c; d_me_B = v
    best_X_goal = None
    d_me_X = INF
    best_v = 1e9
    for c in geo.goals:
        dm = d_wall_py[c][um]
        if dm < INF:
            v = dm + (pen_val if single_stand[(c, my_comp)] == uo else 0.0)
            if v < best_v:
                best_v = v; best_X_goal = c; d_me_X = v

    can_P_me = geo.d_P_py[um] < INF
    can_X_me = geo.d_X_py[um] < INF
    shared_set = geo.shared_set
    bridge_set = geo.bridge_set
    bridge_geom = geo.bridge_geom

    # Best reachable loose items on counters
    best_O_cnt = None
    d_me_O_cnt = INF
    if cnt_onions:
        clog_clear = (not same_comp) and (not can_P_me) and (empty_shared == 0) and (shared_plates == 0) and (len(all_active) > 0) and (len(empty_counters) > 0)
        best_v = 1e9
        for c in cnt_onions:
            dm = d_wall_py[c][um]
            if dm >= INF:
                continue
            if not same_comp:
                if not (can_P_me or clog_clear or (c not in shared_set)):
                    continue
            elif c in bridge_set:
                bg = bridge_geom[c][um]
                if bg is None or not bg[1]:
                    continue
            if unf_mode == 0:
                sd = geo.counter_side_dP.get((c, my_comp), INF)
            elif unf_mode == 1:
                tup = side_dP_each.get((c, my_comp))
                sd = tup[k_u0] if tup is not None else INF
            else:
                tup = side_dP_each.get((c, my_comp))
                sd = min(tup[k] for k in unf_ks) if tup is not None else INF
            v = dm + 0.6 * sd
            if v < best_v:
                best_v = v; best_O_cnt = c; d_me_O_cnt = dm

    best_B_cnt = None
    d_me_B_cnt = INF
    if cnt_plates:
        best_v = 1e9
        for c in cnt_plates:
            dm = d_wall_py[c][um]
            if dm >= INF:
                continue
            if not same_comp:
                if not (can_P_me or (c not in shared_set)):
                    continue
            elif c in bridge_set:
                bg = bridge_geom[c][um]
                if bg is None:
                    continue
                ok_b = bg[2][prio_active_k] if prio_active_k is not None else bg[3]
                if not ok_b:
                    continue
            tup = side_dP_each.get((c, my_comp))
            sd = (tup[prio_active_k] if prio_active_k is not None else geo.counter_side_dP.get((c, my_comp), INF)) if tup is not None else INF
            v = dm + 0.6 * sd
            if v < best_v:
                best_v = v; best_B_cnt = c; d_me_B_cnt = dm

    best_S_cnt = None
    d_me_S_cnt = INF
    if cnt_soups:
        best_v = 1e9
        for c in cnt_soups:
            dm = d_wall_py[c][um]
            if dm >= INF:
                continue
            if not same_comp:
                if not (can_X_me or (c not in shared_set)):
                    continue
            elif c in bridge_set:
                bg = bridge_geom[c][um]
                if bg is None or not bg[4]:
                    continue
            v = dm + side_dX.get((c, my_comp), 10)
            if v < best_v:
                best_v = v; best_S_cnt = c; d_me_S_cnt = dm

    # Dynamic pot-aware handoff / shortcut counters
    best_handoff_onion = None
    handoff_onion_saving = 0.0
    best_handoff_plate = None
    handoff_plate_saving = 0.0
    best_handoff_X = None
    handoff_X_saving = 0.0

    my_dP = geo.d_P_py[um]
    if unf_mode != 2:
        my_dP_unfill = d_P_unfill_py[um]
    else:
        my_dP_unfill = min(d_P_each_py[k][um] for k in unf_ks)
    my_dP_active = d_P_active_py[um]
    my_dX = geo.d_X_py[um]

    if not same_comp:
        if sh_empty:
            bv_o = 1e9; bv_b = 1e9; bv_x = 1e9
            od_o_best = INF; od_b_best = INF; ox_x_best = 10
            for c in sh_empty:
                dm = d_wall_py[c][um]
                if dm >= INF:
                    continue
                tup = side_dP_each.get((c, ot_comp))
                if unf_mode == 0:
                    od_o = geo.counter_side_dP.get((c, ot_comp), INF)
                elif unf_mode == 1:
                    od_o = tup[k_u0] if tup is not None else INF
                else:
                    od_o = min(tup[k] for k in unf_ks) if tup is not None else INF
                od_b = (tup[prio_active_k] if prio_active_k is not None else geo.counter_side_dP.get((c, ot_comp), INF)) if tup is not None else INF
                ox = side_dX.get((c, ot_comp), 10)
                vo = 2.2 * dm + 0.5 * od_o
                if vo < bv_o:
                    bv_o = vo; best_handoff_onion = c; od_o_best = od_o
                vb = 2.2 * dm + 0.5 * od_b + 0.15 * ox
                if vb < bv_b:
                    bv_b = vb; best_handoff_plate = c; od_b_best = od_b
                vx = 2.0 * dm + 0.8 * ox
                if vx < bv_x:
                    bv_x = vx; best_handoff_X = c; ox_x_best = ox
            if best_handoff_onion is not None:
                handoff_onion_saving = 10.0 if my_dP_unfill >= INF else (float(my_dP_unfill - od_o_best) if my_dP_unfill > od_o_best else 0.0)
            if best_handoff_plate is not None:
                handoff_plate_saving = 10.0 if my_dP_active >= INF else (float(my_dP_active - od_b_best) if my_dP_active > od_b_best else 0.0)
            if best_handoff_X is not None:
                handoff_X_saving = 10.0 if my_dX >= INF else (float(my_dX - ox_x_best) if my_dX > ox_x_best else 0.0)
    else:
        if br_empty:
            best_sc_O = 0.0
            best_sc_B = 0.0
            best_sc_X = 0.0
            for c in br_empty:
                bg = bridge_geom[c][um]
                if bg is None:
                    continue
                dm, _, _, _, _, opp_u, opp_dP_any, opp_dX, opp_dP_each, my_d_opp, _ = bg
                if not opp_u:
                    continue
                if unf_mode == 0:
                    opp_dP_un = opp_dP_any
                elif unf_mode == 1:
                    opp_dP_un = opp_dP_each[k_u0]
                else:
                    opp_dP_un = min(opp_dP_each[k] for k in unf_ks)
                opp_dP_ac = opp_dP_each[prio_active_k] if prio_active_k is not None else opp_dP_any

                ot_d_opp = min(dist_uo[u] for u in opp_u)
                ot_ready_opp = (ot_d_opp + 2 < my_d_opp)
                s1 = float(my_dP_unfill - (dm + opp_dP_un))
                s2 = float(my_dP - (dm + opp_dP_any))
                sav_O = s1 if s1 > s2 else s2
                min_sav_O = 0.0 if ot_ready_opp else 2.0
                eff_opp = opp_dP_un if opp_dP_un < opp_dP_any else opp_dP_any
                if eff_opp > 10:
                    eff_opp = 10
                sc_O = sav_O + (1.5 if ot_ready_opp else 0.0) - 0.35 * eff_opp
                if sav_O >= min_sav_O and sc_O > best_sc_O:
                    best_sc_O = sc_O
                    best_handoff_onion = c

                sav_B = float((my_dP_active + my_dX) - (dm + opp_dP_ac + opp_dX))
                if sav_B >= 2.0 and sav_B > best_sc_B:
                    best_sc_B = sav_B
                    best_handoff_plate = c

                sav_X = float(my_dX - (dm + opp_dX))
                if sav_X >= 2.0 and sav_X > best_sc_X:
                    best_sc_X = sav_X
                    best_handoff_X = c

            handoff_onion_saving = best_sc_O
            handoff_plate_saving = best_sc_B
            handoff_X_saving = best_sc_X

    best_handoff_P = best_handoff_plate if my_inv == 5 else best_handoff_onion
    handoff_P_saving = handoff_plate_saving if my_inv == 5 else handoff_onion_saving

    # Clear counter / smart onion pre-staging cache
    clear_pool = non_sh_empty if non_sh_empty else empty_counters
    best_clear = None
    if clear_pool:
        best_v = 1e9
        if my_inv == 3 and n_unf_me == 0 and n_act_me > 0:
            for c in clear_pool:
                dm = d_wall_py[c][um]
                if dm < INF:
                    tup = side_dP_each.get((c, my_comp))
                    sd = (tup[prio_active_k] if prio_active_k is not None else geo.counter_side_dP.get((c, my_comp), INF)) if tup is not None else INF
                    v = dm + 1.5 * sd
                    if v < best_v:
                        best_v = v; best_clear = c
        else:
            for c in clear_pool:
                dm = d_wall_py[c][um]
                if dm < best_v and dm < INF:
                    best_v = dm; best_clear = c

    stage_pot = active_pots[0][3] if active_pots else (unfilled_pots[0][3] if unfilled_pots else (best_handoff_P if best_handoff_P else None))

    # Build valid_mask[16] & action target dictionary
    valid = np.zeros(NUM_MACRO_ACTIONS, dtype=np.bool_)
    targets = {}

    if my_inv == 1:
        if best_O_pile is not None:
            valid[ACT_PICK_ONION_PILE] = True
            targets[ACT_PICK_ONION_PILE] = (best_O_pile, True)
        if best_O_cnt is not None:
            valid[ACT_PICK_ONION_CNT] = True
            targets[ACT_PICK_ONION_CNT] = (best_O_cnt, True)
        if best_B_pile is not None:
            if not (not same_comp and not can_P_me and empty_shared == 0 and shared_plates >= 1):
                valid[ACT_PICK_PLATE_PILE] = True
                targets[ACT_PICK_PLATE_PILE] = (best_B_pile, True)
        if best_B_cnt is not None:
            valid[ACT_PICK_PLATE_CNT] = True
            targets[ACT_PICK_PLATE_CNT] = (best_B_cnt, True)
        if best_S_cnt is not None:
            valid[ACT_PICK_SOUP_CNT] = True
            targets[ACT_PICK_SOUP_CNT] = (best_S_cnt, True)
    elif my_inv == 3:
        if n_unf_me >= 1:
            valid[ACT_PUT_POT_A] = True
            targets[ACT_PUT_POT_A] = (unfilled_pots[0][3], True)
        if n_unf_me >= 2:
            valid[ACT_PUT_POT_B] = True
            targets[ACT_PUT_POT_B] = (unfilled_pots[1][3], True)
        if best_handoff_onion is not None:
            # Universal handoff anti-clog invariant in Cross-Play: never fill the LAST empty shared counter
            # with an onion when no plate is on the shared wall (always reserve 1 shared slot for a plate!).
            reserve_plate = is_cross and (not same_comp) and (not can_P_me) and (shared_plates == 0) and (empty_shared <= 1) and (
                (len(geo.shared_counters) >= 2 and shared_onions >= 1) or (len(all_active) > 0)
            )
            if not reserve_plate:
                valid[ACT_DROP_HANDOFF_POT] = True
                targets[ACT_DROP_HANDOFF_POT] = (best_handoff_onion, True)
        if best_clear is not None:
            valid[ACT_DROP_CLEAR] = True
            targets[ACT_DROP_CLEAR] = (best_clear, True)
    elif my_inv == 5:
        if n_act_me >= 1:
            valid[ACT_SCOOP_POT_A] = True
            targets[ACT_SCOOP_POT_A] = (active_pots[0][3], active_pots[0][0] == 0)
        if n_act_me >= 2:
            valid[ACT_SCOOP_POT_B] = True
            targets[ACT_SCOOP_POT_B] = (active_pots[1][3], active_pots[1][0] == 0)
        if best_handoff_plate is not None:
            valid[ACT_DROP_HANDOFF_PLATE] = True
            targets[ACT_DROP_HANDOFF_PLATE] = (best_handoff_plate, True)
        if best_clear is not None:
            valid[ACT_DROP_CLEAR] = True
            targets[ACT_DROP_CLEAR] = (best_clear, True)
    elif my_inv == 9:
        if best_X_goal is not None:
            valid[ACT_DELIVER_SOUP] = True
            targets[ACT_DELIVER_SOUP] = (best_X_goal, True)
        if best_handoff_X is not None:
            valid[ACT_DROP_HANDOFF_SOUP] = True
            targets[ACT_DROP_HANDOFF_SOUP] = (best_handoff_X, True)
        if best_clear is not None:
            valid[ACT_DROP_CLEAR] = True
            targets[ACT_DROP_CLEAR] = (best_clear, True)

    if stage_pot is not None:
        valid[ACT_STAGE_POT] = True
        targets[ACT_STAGE_POT] = (stage_pot, False)
    valid[ACT_YIELD_WAIT] = True
    targets[ACT_YIELD_WAIT] = (None, False)

    # --- Build 128-dim normalized map-size-invariant relational feature vector ---
    f = [0.0] * OBS_DIM
    inv_map = {1: 0, 3: 1, 5: 2, 9: 3}

    # 1. Self state (0..13)
    f[inv_map.get(my_inv, 0)] = 1.0
    if d_me_O < INF: f[4] = 1.0
    if d_me_B < INF: f[5] = 1.0
    if my_dP < INF: f[6] = 1.0
    if d_me_X < INF: f[7] = 1.0
    if same_comp: f[8] = 1.0
    f[9] = float(role)
    f[10] = 1.0 if my_stuck >= 5 else my_stuck * 0.2
    f[11] = rem * 0.0025
    if rem <= 40: f[12] = 1.0
    if rem <= 25: f[13] = 1.0

    # 2. Partner state & online intent (14..38)
    f[14 + inv_map.get(ot_inv, 0)] = 1.0
    ot_dO = geo.d_O_py[uo]
    ot_dB = geo.d_B_py[uo]
    ot_dP = geo.d_P_py[uo]
    ot_dX = geo.d_X_py[uo]
    if ot_dO < INF: f[18] = 1.0
    if ot_dB < INF: f[19] = 1.0
    if ot_dP < INF: f[20] = 1.0
    if ot_dX < INF: f[21] = 1.0
    d_pair = dist_um[uo]
    f[22] = 1.0 if d_pair >= 15 else d_pair / 15.0
    f[23] = ot_moved
    f[24] = ot_interacted
    f[25] = 1.0 if ot_stuck >= 5 else ot_stuck * 0.2
    f[26] = 1.0 if ot_dO >= 15 else ot_dO / 15.0
    f[27] = 1.0 if ot_dB >= 15 else ot_dB / 15.0
    f[28] = 1.0 if ot_dP >= 15 else ot_dP / 15.0
    f[29] = 1.0 if ot_dX >= 15 else ot_dX / 15.0
    if tracker is not None and tracker.steps > 0:
        ema = tracker.ot_delta_ema
        f[30] = float(ema[0]); f[31] = float(ema[1]); f[32] = float(ema[2]); f[33] = float(ema[3])
        inv_s = 1.0 / tracker.steps
        f[34] = tracker.ot_onion_steps * inv_s
        f[35] = tracker.ot_plate_steps * inv_s
        f[36] = tracker.ot_soup_steps * inv_s
        f[37] = tracker.ot_idle_steps * inv_s
        f[38] = tracker.ot_move_ema

    # 3. Canonical Pot features (39..58) + 5 aggregate (59..63)
    d_min_X = d_me_X if d_me_X < ot_dX else ot_dX
    if d_min_X > 15:
        d_min_X = 15
    pl_min_d = d_me_B if d_me_B < d_me_B_cnt else d_me_B_cnt
    idx = 39
    n_cp = len(canon_pots)
    for slot in range(2):
        if slot < n_cp:
            st, dm, do, p, _, _ = canon_pots[slot]
            onions = 23 - st
            if onions > 3:
                onions = 3
            rem_cook = float(st) if st <= 20 else 20.0
            est_needed = (rem_cook if st <= 20 else 20.0 + 3.0 * (st - 20)) + d_min_X
            f[idx] = 1.0
            if st == 23: f[idx + 1] = 1.0
            f[idx + 2] = onions / 3.0
            if 0 < st <= 20: f[idx + 3] = 1.0
            if st == 0: f[idx + 4] = 1.0
            f[idx + 5] = rem_cook * 0.05
            f[idx + 6] = 1.0 if dm >= 15 else dm / 15.0
            f[idx + 7] = 1.0 if do >= 15 else do / 15.0
            if est_needed < rem: f[idx + 8] = 1.0
            plate_trip = pl_min_d + dm
            if st <= 20 and plate_trip < INF:
                v_pt = (plate_trip - rem_cook) / 15.0
                f[idx + 9] = -1.0 if v_pt < -1.0 else (1.0 if v_pt > 1.0 else v_pt)
            else:
                f[idx + 9] = -1.0
        idx += 10

    f[59] = n_pots_tot * 0.5
    f[60] = n_unfilled_all * 0.5
    f[61] = n_cooking_all * 0.5
    f[62] = n_ready_all * 0.5
    f[63] = tot_need_all / 6.0

    # 4. Distances, comparative advantages, shortcuts, counter economy (64..95)
    f[64] = 1.0 if d_me_O >= 15 else d_me_O / 15.0
    f[65] = 1.0 if d_me_O_cnt >= 15 else d_me_O_cnt / 15.0
    f[66] = 1.0 if d_me_B >= 15 else d_me_B / 15.0
    f[67] = 1.0 if d_me_B_cnt >= 15 else d_me_B_cnt / 15.0
    f[68] = 1.0 if d_me_S_cnt >= 15 else d_me_S_cnt / 15.0
    f[69] = 1.0 if d_me_X >= 15 else d_me_X / 15.0
    f[70] = 1.0 if my_dP >= 15 else my_dP / 15.0
    d_hp = d_wall_py[best_handoff_P][um] if best_handoff_P is not None else INF
    d_hx = d_wall_py[best_handoff_X][um] if best_handoff_X is not None else INF
    f[71] = 1.0 if d_hp >= 15 else d_hp / 15.0
    f[72] = 1.0 if d_hx >= 15 else d_hx / 15.0

    v = ((ot_dO if ot_dO < 20 else 20) - (d_me_O if d_me_O < 20 else 20)) / 15.0
    f[73] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
    v = ((ot_dB if ot_dB < 20 else 20) - (d_me_B if d_me_B < 20 else 20)) / 15.0
    f[74] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
    v = ((ot_dP if ot_dP < 20 else 20) - (my_dP if my_dP < 20 else 20)) / 15.0
    f[75] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
    v = ((ot_dX if ot_dX < 20 else 20) - (d_me_X if d_me_X < 20 else 20)) / 15.0
    f[76] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)

    f[77] = 1.0 if handoff_P_saving >= 10.0 else handoff_P_saving * 0.1
    f[78] = 1.0 if handoff_X_saving >= 10.0 else handoff_X_saving * 0.1
    if bridge_set: f[79] = 1.0

    n_co = len(cnt_onions); f[80] = 1.0 if n_co >= 4 else n_co * 0.25
    n_cp2 = len(cnt_plates); f[81] = 1.0 if n_cp2 >= 4 else n_cp2 * 0.25
    n_cs = len(cnt_soups); f[82] = 1.0 if n_cs >= 4 else n_cs * 0.25
    f[83] = 1.0 if empty_shared >= 4 else empty_shared * 0.25
    f[84] = 1.0 if shared_onions >= 4 else shared_onions * 0.25
    f[85] = 1.0 if shared_plates >= 4 else shared_plates * 0.25
    f[86] = n_unf_me * 0.5
    f[87] = n_act_me * 0.5

    if n_unf_me >= 1 and unfilled_pots[0][2] < unfilled_pots[0][1]: f[88] = 1.0
    if n_act_me >= 1 and active_pots[0][2] < active_pots[0][1]: f[89] = 1.0
    if ot_inv == 5: f[90] = 1.0
    if ot_inv == 3: f[91] = 1.0
    if ot_inv == 9: f[92] = 1.0
    if my_dP < INF and ot_dP >= INF: f[93] = 1.0
    if my_dP >= INF and ot_dP < INF: f[94] = 1.0
    f[95] = geo.n_floor / 60.0

    # 5. v3 Strategic Features (96..111)
    my_r_OP = geo.room_OP.get(my_comp, INF)
    if my_r_OP > 20: my_r_OP = 20
    ot_r_OP = geo.room_OP.get(ot_comp, INF)
    if ot_r_OP > 20: ot_r_OP = 20
    v = (ot_r_OP - my_r_OP) * 0.1
    f[96] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
    v = (ot_r_BPX_s - my_r_BPX_s) * 0.1
    f[97] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
    if ot_inv == 5 and ot_r_BPX_s <= my_r_BPX_s + 1: f[98] = 1.0

    if n_unf_me >= 1:
        dm0 = unfilled_pots[0][1]
        f[99] = 1.0 if dm0 >= 15 else dm0 / 15.0
        f[100] = (23 - unfilled_pots[0][0]) / 3.0
    else:
        f[99] = 1.0
    if n_unf_me >= 2:
        dm1 = unfilled_pots[1][1]
        f[101] = 1.0 if dm1 >= 15 else dm1 / 15.0
        f[102] = (23 - unfilled_pots[1][0]) / 3.0
    else:
        f[101] = 1.0

    plate_trip_base = 0 if my_inv == 5 else pl_min_d
    if n_act_me >= 1:
        st_a, dm_a = active_pots[0][0], active_pots[0][1]
        f[103] = 1.0 if dm_a >= 15 else dm_a / 15.0
        eta_a = dm_a if my_inv == 5 else (plate_trip_base + dm_a)
        if eta_a < INF:
            v = (st_a - eta_a) / 15.0
            f[104] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
        else:
            f[104] = 1.0
    else:
        f[103] = 1.0; f[104] = 1.0
    if n_act_me >= 2:
        st_b, dm_b = active_pots[1][0], active_pots[1][1]
        f[105] = 1.0 if dm_b >= 15 else dm_b / 15.0
        eta_b = dm_b if my_inv == 5 else (plate_trip_base + dm_b)
        if eta_b < INF:
            v = (st_b - eta_b) / 15.0
            f[106] = -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
        else:
            f[106] = 1.0
    else:
        f[105] = 1.0; f[106] = 1.0

    # 5c. Bridge / Handoff partner-side awareness (107..111)
    if best_handoff_onion is not None:
        if not same_comp:
            us = geo.adj_by_comp.get((best_handoff_onion, ot_comp), ())
            od = min((dist_uo[u] for u in us), default=INF)
            f[107] = 1.0
            f[108] = 1.0 if od >= 15 else od / 15.0
        else:
            bg = bridge_geom[best_handoff_onion][um]
            if bg is not None and bg[5]:
                od = min(dist_uo[u] for u in bg[5])
                if od < bg[10]: f[107] = 1.0
                f[108] = 1.0 if od >= 15 else od / 15.0
            else:
                f[108] = 1.0
    else:
        f[108] = 1.0

    if best_handoff_plate is not None:
        if not same_comp:
            us = geo.adj_by_comp.get((best_handoff_plate, ot_comp), ())
            od = min((dist_uo[u] for u in us), default=INF)
            f[109] = 1.0
            f[110] = 1.0 if od >= 15 else od / 15.0
        else:
            bg = bridge_geom[best_handoff_plate][um]
            if bg is not None and bg[5]:
                od = min(dist_uo[u] for u in bg[5])
                if od < bg[10]: f[109] = 1.0
                f[110] = 1.0 if od >= 15 else od / 15.0
            else:
                f[110] = 1.0
    else:
        f[110] = 1.0

    if ((best_O_cnt is not None and (best_O_cnt in bridge_set or best_O_cnt in shared_set)) or
        (best_B_cnt is not None and (best_B_cnt in bridge_set or best_B_cnt in shared_set))):
        f[111] = 1.0

    for a_i in range(NUM_MACRO_ACTIONS):
        if valid[a_i]:
            f[112 + a_i] = 1.0

    return np.array(f, dtype=np.float32), valid, targets, geo, prev_ot_pos


def execute_macro_action(macro_act, obs, role, targets, geo, prev_ot_pos, tracker=None, rng=None, is_cross=False):
    """Translate selected macro-action into a primitive action in {0..5}."""
    me = obs["players"][role]
    ot = obs["players"][1 - role]
    my_pos = tuple(me["position"])
    ot_pos = tuple(ot["position"])
    my_dir = int(me["direction"])
    my_inv = int(me["inventory"])
    ot_inv = int(ot["inventory"])
    my_stuck = tracker.my_stuck if tracker else 0
    ot_stuck = tracker.other_stuck if tracker else 0

    last_failed = tracker.last_failed_cell if tracker else None
    detour_t = tracker.detour_timer if tracker else 0
    osc_c = tracker.osc_count if tracker else 0
    wait_b = tracker.wait_break if tracker else 0
    cur_tgt = targets[macro_act][0] if macro_act in targets else None
    if tracker is not None and cur_tgt != tracker.last_target_cell:
        detour_t = 0
        tracker.last_target_cell = cur_tgt
    prev_cell = None
    if tracker is not None and len(tracker.pos_hist) >= 2 and tracker.pos_hist[-2][0] != my_pos:
        prev_cell = tracker.pos_hist[-2][0]
    new_detour_t = 0
    new_wait_b = 0

    # Universal anti-oscillation / limit-cycle breaker (covers period-2 AND general period-k cycles!)
    if wait_b > 0:
        prim = 4
        new_wait_b = wait_b - 1
    elif osc_c >= 1:
        if role == 0 and osc_c <= (1 if is_cross else 2):
            # Role 0 pauses briefly (1 step in cross-play, 3 steps in self-play) so polite partners pass;
            # on osc_c >= 2 in cross-play, actively detour around stubborn partners!
            prim = 4
            new_wait_b = 0 if is_cross else 2
            if tracker is not None:
                tracker.pos_hist.clear()
        elif macro_act == ACT_YIELD_WAIT or macro_act not in targets or targets[macro_act][0] is None:
            prim = geo.yield_step(my_pos, ot_pos, target=None, rng=rng, force_move=is_cross, banned_cell=prev_cell)
            new_detour_t = 4
        else:
            target_cell, want_interact = targets[macro_act]
            prim, new_detour_t = geo.step_toward(
                my_pos, my_dir, ot_pos, prev_ot_pos, target_cell,
                want_interact=want_interact, my_stuck=my_stuck, other_stuck=ot_stuck,
                my_inv=my_inv, other_inv=ot_inv, role=role, rng=rng,
                last_failed_cell=prev_cell if prev_cell is not None else last_failed,
                detour_timer=max(detour_t, 5), osc_count=osc_c, is_cross=is_cross,
            )
            new_detour_t = max(new_detour_t, 6)
            if tracker is not None and osc_c >= 3:
                tracker.pos_hist.clear()
    elif macro_act == ACT_YIELD_WAIT or macro_act not in targets:
        # Yield if adjacent to partner, never ping-ponging back to prev_cell!
        if abs(my_pos[0] - ot_pos[0]) + abs(my_pos[1] - ot_pos[1]) <= 1:
            prim = geo.yield_step(my_pos, ot_pos, target=None, rng=rng, force_move=False, banned_cell=prev_cell)
        else:
            prim = 4
    else:
        target_cell, want_interact = targets[macro_act]
        if target_cell is None:
            prim = 4
        else:
            prim, new_detour_t = geo.step_toward(
                my_pos, my_dir, ot_pos, prev_ot_pos, target_cell,
                want_interact=want_interact, my_stuck=my_stuck, other_stuck=ot_stuck,
                my_inv=my_inv, other_inv=ot_inv, role=role, rng=rng,
                last_failed_cell=last_failed, detour_timer=detour_t, osc_count=osc_c,
                is_cross=is_cross,
            )

    if tracker is not None:
        tracker.last_my_action = int(prim)
        tracker.detour_timer = int(new_detour_t)
        tracker.wait_break = int(new_wait_b)
    return int(prim)
