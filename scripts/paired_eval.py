"""Reproducible development comparisons on public maps and generated layouts.
Uses FastOvercookedEnv, never the leaderboard. Run once for each source directory.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arena.maps import FAMILIES, generate
from fast_env import FastOvercookedEnv
from policy_lib import greedy


def init(src):
    global Agent, weights
    weights = Path(src).resolve()
    sys.path.insert(0, str(weights))
    import submission
    assert Path(submission.__file__).parent.resolve() == weights
    Agent = submission.Agent


def evaluate(task):
    spec, style, role, seed, n = task
    envs = [FastOvercookedEnv(spec) for _ in range(n)]
    obs = [e.reset(np.random.default_rng(seed+i), swap_starts=style != 'self' and i%2 == 1)
           for i, e in enumerate(envs)]
    rng = [np.random.default_rng(seed+5000+i) for i in range(n)]
    started = time.perf_counter()
    team = {}
    for r in range(2):
        if style == 'self' or role == r:
            a = Agent(weights)
            a.reset([seed+1000+2*i+r for i in range(n)], r)
            team[r] = a
    init_wall = time.perf_counter() - started
    if style in ('frozen','noisy'):
        # Local proxy only. The teacher weights used in OJ are not public.
        from partner_bots import FrozenRLBot
        from nn_policy import NumpyRecurrentActor
        noisy = style == 'noisy'
        actor = NumpyRecurrentActor(weights / ('cross_weights.npz' if noisy else 'port_weights_1.npz'))
        bots = [FrozenRLBot(actor, temperature=0.7 if noisy else 0.45,
                            extra_noise=0.08 if noisy else 0.) for _ in envs]
        for i, bot in enumerate(bots):
            bot.reset(seed+5000+i, 1-role)
    scores = [0]*n
    idle = [0]*n
    deliveries = [[] for _ in envs]
    mode_steps = [0]*n
    end_onions = [0]*n
    cpu = peak = agent_wall = peak_wall = 0
    for t in range(400):
        acts = []
        for r in range(2):
            if r in team:
                w0 = time.perf_counter()
                t0 = time.process_time()
                moves = team[r].act_batch(obs)
                dt = time.process_time()-t0
                elapsed = time.perf_counter() - w0
                agent_wall += elapsed
                peak_wall = max(peak_wall, elapsed)
                cpu += dt
                peak = max(peak, dt)
                assert len(moves) == n and all(type(x) is int and 0 <= x < 6 for x in moves)
            elif style in ('frozen','noisy'):
                moves = [b.act(o) for b,o in zip(bots,obs)]
            else:
                moves = [greedy(o, r, gen, style) for o, gen in zip(obs, rng)]
            acts.append(moves)
        for i, e in enumerate(envs):
            mode_steps[i] += int(team[role].controllers[i].partner_is_greedy)
            old = e.inv[role]
            idle[i] += int(acts[role][i] == 4)
            obs[i], rew, _, _ = e.step(acts[0][i], acts[1][i])
            end_onions[i] += int(t >= 378 and old == 1 and e.inv[role] == 3)
            scores[i] += int(rew)
            if rew:
                deliveries[i].append(t+1)
    return dict(map=spec["id"], family=spec["family"], style=style, role=role, seed=seed,
                orders=scores, idle=idle, greedy_steps=mode_steps, late_onions=end_onions,
                deliveries=deliveries, cpu=cpu, peak=peak, init_wall=init_wall,
                agent_wall=agent_wall, peak_wall=peak_wall)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=ROOT/'src')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--episodes', type=int, default=2)
    p.add_argument('--seed', type=int, default=3000)
    p.add_argument('--maps', choices=['both', 'known', 'new'], default='both')
    p.add_argument('--families', nargs='+', default=FAMILIES)
    p.add_argument('--styles', nargs='+', default=['balanced', 'delivery', 'patient', 'self'])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    maps = [] if args.maps == 'new' else json.loads((ROOT/'public-maps.json').read_text())
    if args.maps != 'known':
        maps += [generate(f, args.seed+100*j+i) for j,f in enumerate(FAMILIES) for i in (1,2)]
    tasks = [(m,style,r,args.seed+1000*r,args.episodes) for m in maps if m['family'] in args.families
             for style in args.styles for r in ([0] if style == 'self' else [0,1])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.src,)) as pool:
        with args.output.open('w',encoding='utf-8') as out:
            for row in pool.map(evaluate,tasks):
                print(json.dumps(row), file=out, flush=True)
    print(len(tasks), 'conditions in', round(time.perf_counter()-t,2), 's')


if __name__ == '__main__':
    main()
