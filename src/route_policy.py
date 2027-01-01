"""Join a cooperative trajectory from public training or static geometry.

The layout planner never receives live positions, inventories, episode
histories, partner predictions or seeds. Each controller independently finds
its own entry point, checks both players and abandons the route on divergence.
"""
import json
from pathlib import Path
from collections import deque

import rl_rollout_planner as rp


def load(path):
    file = Path(path)/"routes.json"
    if not file.exists():
        return {}
    result = {}
    for row in json.loads(file.read_text(encoding='utf-8')):
        seq = list(map(int,row["actions"]))
        result[tuple(row["grid"])] = (row["starts"],list(zip(seq[::2],seq[1::2])))
    return result


def layout(s):
    # Loose items occupy ordinary counters and never change the layout.
    glyphs = {1:" ", 4:"O", 6:"B", 7:"X", 8:"P"}
    return tuple("".join(glyphs.get(v,"W") for v in row) for row in s.objects)


class LayoutPlan:
    """Memoize a deterministic function of floor geometry and frozen actors.

    Each call generates at most one short segment of a synthetic 400-step
    episode. The start cells are picked entirely from static distances.
    """
    def __init__(self, geo, actors, chunk_len, lookahead, samples):
        cells = range(geo.n_floor)
        first = min(cells, key=lambda i: (geo.d_O_py[i], geo.d_P_py[i]))
        other = [i for i in cells if i != first and
                 (geo.num_comps == 1 or geo.comp_py[i] != geo.comp_py[first])]
        second = min(other, key=lambda i: (geo.d_O_py[i], geo.d_P_py[i]))
        self.starts = (geo.floor_cells[first], geo.floor_cells[second])
        objects = [[2 if wall else 1 for wall in row] for row in geo.walls_py]
        timers = [[0]*geo.w for _ in range(geo.h)]
        for kind, stations in ((4,geo.onion_piles), (6,geo.plate_piles), (7,geo.goals), (8,geo.pots)):
            for x,y in stations:
                objects[y][x] = kind
                if kind == 8:
                    timers[y][x] = 23
        players = [dict(position=p, inventory=1, direction=0) for p in self.starts]
        self.sim = rp.MicroSim(dict(players=players, objects=objects,
                                    pot_timers=timers, remaining=400), geo)
        self.actors = actors
        self.chunk_len = chunk_len
        self.lookahead = lookahead
        self.samples = samples
        self.parts = []
        self.alternative = None
        self.value = 0.0
        self.seed_offset = 0

    def prepare(self, tick):
        """Spread two geometry-only continuations over distinct batch calls.

        Both paths have exactly the same opening. Only the static simulation
        enters this comparison, independent of robot starts or partner data.
        """
        if tick == 8 and self.alternative is None:
            from copy import copy
            other = copy(self)
            other.parts = self.parts[:1]
            other.value = 0.0
            other.sim = self.opening.clone()
            other.chunk_len = 34
            other.lookahead = 66
            other.seed_offset = 17073
            self.alternative = other
        if 8 <= tick <= 18:
            self.segment(tick-7)
        elif 19 <= tick <= 29:
            self.alternative.segment(tick-18)
        if tick == 29 and self.alternative.value > self.value:
            return self.alternative
        return self

    def segment(self, index):
        if index < len(self.parts):
            return self.parts[index]
        if not self.sim.rem or index >= 12:
            return ()
        assert index == len(self.parts)
        plan, _ = rp._plan_self_chunk(
            self.sim, self.sim.geo, self.actors, chunk_len=self.chunk_len,
            lookahead=self.lookahead, n_samples=self.samples, seed=60000 + self.seed_offset + 97*self.sim.rem)
        actions = tuple((x,y) for x,y,*_ in plan)
        for a,b in actions:
            served = self.sim.step(a,b)
            if index and served:
                # Leave a small arrival margin for the path to the join point.
                self.value += served * (min(1., (self.sim.rem+1)/6) + self.sim.rem*0.0001)
        if index == 0:
            self.opening = self.sim.clone()
        self.parts.append(actions)
        return actions


def connect(s, starts, actions):
    g = s.geo
    ref = s.clone()
    ref.pos = [list(p) for p in starts]
    ref.dir = [0,0]
    ref.inv = [1,1]
    for x,y in g.counters:
        ref.objects[y][x] = 2
    for x,y in g.pots:
        ref.pot_timers[y][x] = 23

    # Find compatible join points from the opening. Roles can be exchanged
    # when both are in the same connected component.
    ids = g.cell_to_id
    initial = tuple(ids[tuple(p)] for p in s.pos)
    candidates = {}
    for k,(x,y) in enumerate(actions[:22]):
        if s.objects == ref.objects and s.pot_timers == ref.pot_timers:
            for rev in (False,True):
                if s.inv != (ref.inv[::-1] if rev else ref.inv):
                    continue
                goal = tuple(ids[tuple(p)] for p in (ref.pos[::-1] if rev else ref.pos))
                lower = max(g.dist_py[a][b] for a,b in zip(initial,goal))
                if lower <= 14:
                    candidates.setdefault(goal,[]).append((k,rev,tuple(ref.dir),lower))
        ref.step(x,y)
    if not candidates:
        return None
    # Breadth first search in the product of the two walkable graphs.
    moves = [lst+[(4,i)] for i,lst in enumerate(g.neighbors)]
    queue = deque([(initial,[],tuple(s.dir))])
    seen = {initial}
    best = None
    while queue:
        pos, prefix, dirs = queue.popleft()
        for k,rev,face,_ in candidates.pop(pos,()):
            turns = [4,4]
            for r in (0,1):
                j = r ^ rev
                first = next((a[j] for a in actions[k:] if a[j]!=4),4)
                if first == 5 and dirs[r]!=face[j]:
                    turns[r] = face[j]
            path = prefix + ([tuple(turns)] if turns!=[4,4] else [])
            cost = len(path)-k
            if best is None or cost < best[0]:
                best = cost,path,k,rev
        if not candidates:
            break
        if len(prefix)>=14:
            continue
        if best is not None and len(prefix)+1-max(z[0] for group in candidates.values() for z in group)>=best[0]:
            break
        for a,u in moves[pos[0]]:
            for b,v in moves[pos[1]]:
                pair=(u,v)
                if u==v or pair==pos[::-1] or pair in seen:
                    continue
                seen.add(pair)
                queue.append((pair,prefix+[(a,b)],(a if a<4 else dirs[0],b if b<4 else dirs[1])))
    if best is None:
        return None
    _,path,k,rev=best
    seq=path+[pair[::-1] if rev else pair for pair in actions[k:]]
    return replay(s, seq, rev), rev


def replay(s, seq, reverse=False):
    sim = s.clone()
    plan = []

    def emit(a, b):
        plan.append((a,b,tuple(sim.pos[0]),tuple(sim.pos[1]),*sim.inv,*sim.dir))
        sim.step(a,b)

    for a,b in seq:
        if not sim.rem:
            break
        if reverse and a == b == 5:
            # The engine resolves simultaneous interactions in player order.
            # E.g. scoop then refill works, but refill then scoop loses an
            # onion placement. Split only the order-sensitive pairs.
            normal, swapped = sim.clone(), sim.clone()
            normal.step(5,5)
            swapped.pos.reverse()
            swapped.dir.reverse()
            swapped.inv.reverse()
            swapped.step(5,5)
            if normal.inv != swapped.inv[::-1]:
                emit(4,5)
                if sim.rem:
                    emit(5,4)
                continue
        emit(a,b)
    return plan or None
