"""Check that shortening joint plans preserves interactions, items and deliveries."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import kitchen_core as kc
from fast_env import FastOvercookedEnv
from rl_rollout_planner import MicroSim, _retime_joint_plan


def replay(start, plan):
    s = start.clone()
    soups = 0
    changes = [[], []]
    for frame in plan:
        if len(frame) > 2:
            assert frame[2:] == (tuple(s.pos[0]), tuple(s.pos[1]), *s.inv)
        before = s.inv[:]
        soups += s.step(*frame[:2])
        for r in range(2):
            if s.inv[r] != before[r]:
                changes[r].append((tuple(s.pos[r]), s.dir[r], s.inv[r]))
    return s, soups, changes


def check(start, plan):
    new = _retime_joint_plan(start, plan)
    assert 0 < len(new) <= len(plan)
    old, count, changes = replay(start, plan)
    end, actual, events = replay(start, new)
    assert actual == count and changes == events
    assert end.objects == old.objects and end.inv == old.inv and end.pos == old.pos
    for _ in range(len(plan)-len(new)):
        end.step(4,4)
    for x,y in start.geo.pots:
        a,b = end.pot_timers[y][x], old.pot_timers[y][x]
        assert a == b or a < b <= 20
    return len(plan)-len(new)


def main():
    rng = np.random.default_rng(123)
    maps = json.loads((ROOT / 'public-maps.json').read_text())
    shortened = 0
    for m in maps:
        env = FastOvercookedEnv(m)
        obs = env.reset(rng)
        geo = kc.get_map_geo(env.wall_map, env.objects)
        start = MicroSim(obs,geo)
        for _ in range(50):
            plan = [tuple(map(int,row)) for row in rng.integers(0,6,(48,2))]
            shortened += check(start,plan) > 0
        if m["id"] == "cramped_room":
            # A premature scoop must wait for the timer, then deliver to X.
            start.pos = [[2,1],[1,1]]
            start.dir = [0,3]
            start.inv = [5,1]
            start.pot_timers[0][2] = 4
            plan = [(4,4)]*7 + [(5,4),(2,4),(1,4),(1,4),(5,4)]
            assert replay(start,plan)[1] == 1
            # Three excess waits plus a redundant turn toward the goal.
            assert check(start,plan) == 4
    assert shortened > 0
    print("Replay checks passed. Shortened",shortened,"of",len(maps)*50,"random plans.")


if __name__ == "__main__":
    main()
