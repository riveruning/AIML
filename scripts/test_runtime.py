"""Exercise the V10 batch, reset, geometry-only planning and search invariants."""
import argparse
import sys
from pathlib import Path

import paired_eval as pe
import numpy as np


def check_copies(spec):
    import kitchen_core as kc
    from rl_rollout_planner import MicroSim
    env = pe.FastOvercookedEnv(spec)
    obs = env.reset(np.random.default_rng(814))
    geo = kc.get_map_geo(env.wall_map, env.objects)
    s = MicroSim(obs, geo)
    # Make a pickup/drop possible, even in a room without a pile.
    cell = geo.counters[0]
    stand, face = geo.adj[cell][0]
    s.pos[0], s.dir[0], s.inv[0] = list(geo.floor_cells[stand]), face, 3
    x, y = geo.pots[0]
    s.pot_timers[y][x] = 8
    before = s.state_key()
    branch = s.clone(search=True)
    for _ in range(2):
        branch.step(5,4)
        assert s.state_key() == before
    assert branch.inv[0] == 3 and branch.pot_timers[y][x] == 6


def check_interaction_order():
    import kitchen_core as kc
    from rl_rollout_planner import MicroSim
    from route_policy import replay
    env = pe.FastOvercookedEnv(pe.generate("multiroom", 9502))
    obs = env.reset(np.random.default_rng(9102))
    geo = kc.get_map_geo(env.wall_map, env.objects)
    sim = MicroSim(obs, geo)
    # Recreate the scoop/refill at t=185, with the robots exchanged.
    sim.pos, sim.dir, sim.inv = [[5,1],[4,2]], [1,2], [3,5]
    sim.pot_timers[2][5] = 0
    failed = sim.clone()
    failed.step(5,5)
    assert failed.inv == [3,9]
    plan = replay(sim, [(5,5)], reverse=True)
    assert [f[:2] for f in plan] == [(4,5),(5,4)]
    for frame in plan:
        sim.step(*frame[:2])
    assert sim.inv == [1,9] and sim.pot_timers[2][5] == 22
    # Two onions fit into an empty pot in either order, without an extra wait.
    sim.inv = [3,3]
    sim.pot_timers[2][5] = 23
    assert len(replay(sim, [(5,5)], reverse=True)) == 1


def check_actions(spec, style, role, index):
    n = 16
    envs = [pe.FastOvercookedEnv(spec) for _ in range(n)]
    obs = [env.reset(np.random.default_rng(8300+i), swap_starts=(style != "self" and i%2 == 1))
           for i,env in enumerate(envs)]
    rngs = [np.random.default_rng(9200+i) for i in range(n)]
    agents = {}
    for r in (0,1):
        if style == "self" or r == role:
            seeds = [4100+i*2+r for i in range(n)]
            full = pe.Agent(pe.weights)
            full.reset(seeds,r)
            single = pe.Agent(pe.weights)
            single.reset([seeds[index]],r)
            agents[r] = full,single,seeds
    initial = obs
    for t in range(400):
        acts = []
        for r in (0,1):
            if r in agents:
                full,single,_ = agents[r]
                moves = full.act_batch(obs)
                alone = single.act_batch([obs[index]])[0]
                assert moves[index] == alone, (spec["id"],style,r,t,moves[index],alone)
            else:
                moves = [pe.greedy(o,r,g,style) for o,g in zip(obs,rngs)]
            acts.append(moves)
        if not t:
            opening = acts
        obs = [env.step(a,b)[0] for env,a,b in zip(envs,*acts)]
    for r,(full,_,seeds) in agents.items():
        assert all(0 <= c.searches_left <= 44 for c in full.controllers)
        if style == "self":
            assert full._chunk_cache and all(len(p.parts) <= 12 for p in full._chunk_cache.values())
            assert any(len(p.parts) > 1 for p in full._chunk_cache.values())
        else:
            assert any(c.searches_left < 44 for c in full.controllers)
        full.reset(seeds,r)
        assert not full._chunk_cache and full.act_batch(initial) == opening[r]
    print(spec["id"], style, role, "all 400 actions identical at slot",index)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=pe.ROOT/"src")
    args = p.parse_args()
    pe.init(args.src)
    for name in ("submission","kitchen_core","nn_policy","rl_rollout_planner","route_policy"):
        assert Path(sys.modules[name].__file__).resolve().parent == pe.weights
    check_interaction_order()
    for family in pe.FAMILIES:
        check_copies(pe.generate(family, 32000))
    check_actions(pe.generate("multiroom", 9502), "self", 0, 5)
    check_actions(pe.generate("ring", 12068), "self", 0, 13)
    check_actions(pe.generate("handoff", 12601), "self", 0, 2)
    check_actions(pe.generate("bottleneck", 16407), "delivery", 1, 7)
    check_actions(pe.generate("multiroom", 15731), "balanced", 0, 0)
    assert Path(sys.modules["response_search"].__file__).resolve().parent == pe.weights
    print("Search copy isolation, reset and full episode batch tests passed.")


if __name__ == "__main__":
    main()
