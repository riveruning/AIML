"""Bit-exact fast Python/NumPy mirror of JaxMARL Overcooked for rapid RL training.

Always verify against official arena.engine.Engine before trusting training runs.
"""
import numpy as np

DIRS = ((0, -1), (0, 1), (1, 0), (-1, 0))
CHAR_TO_OBJ = {" ": 1, "W": 2, "O": 4, "B": 6, "X": 7, "P": 8}


class FastOvercookedEnv:
    """Single-instance bit-exact mirror of JaxMARL Overcooked (via arena.engine.Engine)."""

    def __init__(self, spec, horizon=400):
        self.spec = spec
        self.horizon = horizon
        grid = spec["grid"]
        self.h = len(grid)
        self.w = len(grid[0])
        self.base_objects = np.empty((self.h, self.w), dtype=np.uint8)
        self.wall_map = np.zeros((self.h, self.w), dtype=np.uint8)
        self.pots = []
        for y, row in enumerate(grid):
            for x, c in enumerate(row):
                self.base_objects[y, x] = CHAR_TO_OBJ[c]
                if c != " ":
                    self.wall_map[y, x] = 1
                if c == "P":
                    self.pots.append((x, y))
        self.starts = [tuple(p) for p in spec["starts"]]

        # Connected floor components for random_spawn
        floor = {(x, y) for y in range(self.h) for x in range(self.w) if grid[y][x] == " "}
        self.components = []
        for st in self.starts:
            reached = {st}
            q = [st]
            while q:
                x, y = q.pop()
                for dx, dy in DIRS:
                    nx, ny = x + dx, y + dy
                    if (nx, ny) in floor and (nx, ny) not in reached:
                        reached.add((nx, ny))
                        q.append((nx, ny))
            self.components.append(sorted(reached))
        self.shared_comp = self.components[0] == self.components[1]

        self.objects = None
        self.pot_timers = None
        self.pos = None
        self.dirs = None
        self.inv = None
        self.t = 0

    def reset(self, rng=None, random_spawn=None, swap_starts=False):
        if rng is None:
            rng = np.random.default_rng()
        if random_spawn is None:
            random_spawn = self.spec.get("source") == "generated"
        self.objects = self.base_objects.copy()
        self.pot_timers = np.zeros((self.h, self.w), dtype=np.uint8)
        for px, py in self.pots:
            self.pot_timers[py, px] = 23

        if random_spawn:
            c0, c1 = self.components[0], self.components[1]
            i0 = int(rng.integers(0, len(c0)))
            if self.shared_comp:
                i1 = (i0 + int(rng.integers(1, len(c1)))) % len(c1)
            else:
                i1 = int(rng.integers(0, len(c1)))
            p0, p1 = c0[i0], c1[i1]
        else:
            p0, p1 = self.starts[0], self.starts[1]

        if swap_starts:
            p0, p1 = p1, p0

        self.pos = [[p0[0], p0[1]], [p1[0], p1[1]]]
        self.dirs = [int(rng.integers(0, 4)), int(rng.integers(0, 4))]
        self.inv = [1, 1]
        self.t = 0
        return self.get_obs()

    def load_from_obs(self, obs):
        """Sync exact internal state from an arena.engine.Engine observation dict."""
        self.objects = np.asarray(obs["objects"], dtype=np.uint8).copy()
        self.pot_timers = np.asarray(obs["pot_timers"], dtype=np.uint8).copy()
        self.pos = [list(obs["players"][0]["position"]), list(obs["players"][1]["position"])]
        self.dirs = [int(obs["players"][0]["direction"]), int(obs["players"][1]["direction"])]
        self.inv = [int(obs["players"][0]["inventory"]), int(obs["players"][1]["inventory"])]
        self.t = int(obs["step"])

    def get_obs(self):
        return {
            "width": self.w,
            "height": self.h,
            "step": self.t,
            "remaining": self.horizon - self.t,
            "objects": self.objects.copy(),
            "pot_timers": self.pot_timers.copy(),
            "walls": self.wall_map,
            "players": [
                {"position": [self.pos[0][0], self.pos[0][1]], "direction": self.dirs[0], "inventory": self.inv[0]},
                {"position": [self.pos[1][0], self.pos[1][1]], "direction": self.dirs[1], "inventory": self.inv[1]},
            ],
        }

    def step(self, a0, a1):
        actions = (int(a0), int(a1))
        old_pos = ((self.pos[0][0], self.pos[0][1]), (self.pos[1][0], self.pos[1][1]))
        old_dirs = (self.dirs[0], self.dirs[1])
        w, h = self.w, self.h
        wall = self.wall_map

        # 1. Movement
        cand = []
        new_dirs = [old_dirs[0], old_dirs[1]]
        for j in (0, 1):
            a = actions[j]
            if a < 4:
                dx, dy = DIRS[a]
                nx, ny = old_pos[j][0] + dx, old_pos[j][1] + dy
                if 0 <= nx < w and 0 <= ny < h and not wall[ny, nx]:
                    cand.append((nx, ny))
                else:
                    cand.append(old_pos[j])
                new_dirs[j] = a
            else:
                cand.append(old_pos[j])

        # Collision & swap prevention
        if cand[0] == cand[1] or (cand[0] == old_pos[1] and cand[1] == old_pos[0]):
            new_pos0, new_pos1 = old_pos[0], old_pos[1]
        else:
            new_pos0, new_pos1 = cand[0], cand[1]

        self.pos[0][0], self.pos[0][1] = new_pos0
        self.pos[1][0], self.pos[1][1] = new_pos1
        self.dirs[0], self.dirs[1] = new_dirs[0], new_dirs[1]

        # 2. Interactions (Agent 0 first, Agent 1 second; using PRE-move pos and dir!)
        reward = 0.0
        shaped = [0.0, 0.0]
        objs = self.objects
        timers = self.pot_timers

        for j in (0, 1):
            if actions[j] != 5:
                continue
            dx, dy = DIRS[old_dirs[j]]
            fx, fy = old_pos[j][0] + dx, old_pos[j][1] + dy
            if not (0 <= fx < w and 0 <= fy < h):
                continue
            obj = int(objs[fy, fx])
            inv = self.inv[j]

            if obj == 8:  # pot
                ps = int(timers[fy, fx])
                if ps > 20 and inv == 3:
                    timers[fy, fx] = ps - 1
                    self.inv[j] = 1
                    shaped[j] += 3.0
                elif ps == 0 and inv == 5:
                    timers[fy, fx] = 23
                    self.inv[j] = 9
                    shaped[j] += 5.0
            elif wall[fy, fx]:  # counter / pile / goal (not pot)
                if obj == 7 and inv == 9:
                    self.inv[j] = 1
                    reward += 1.0  # 20 raw / 20 = 1 soup order
                elif obj == 2 and inv != 1:
                    objs[fy, fx] = inv
                    self.inv[j] = 1
                elif inv == 1:
                    if obj == 4:
                        self.inv[j] = 3
                    elif obj == 6:
                        # Plate pickup shaping (same as JaxMARL)
                        no_plates = not np.any(objs == 5)
                        n_plates_inv = (1 if self.inv[0] == 5 else 0) + (1 if self.inv[1] == 5 else 0)
                        n_nonempty_pots = sum(1 for px, py in self.pots if timers[py, px] != 23)
                        if no_plates and n_plates_inv < n_nonempty_pots:
                            shaped[j] += 3.0
                        self.inv[j] = 5
                    elif obj in (3, 5, 9):
                        self.inv[j] = obj
                        objs[fy, fx] = 2

        # 3. Cook pots
        for px, py in self.pots:
            ps = int(timers[py, px])
            if 0 < ps <= 20:
                timers[py, px] = ps - 1

        self.t += 1
        done = self.t >= self.horizon
        return self.get_obs(), reward, done, {"shaped": shaped}
