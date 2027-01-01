"""Use frozen MAPPO actors to search for cooperative trajectories on public training layouts."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from concurrent.futures import ProcessPoolExecutor
import json
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT.parent/'submissions/lab4-v9'
sys.path.insert(0,str(ROOT/'src'))
from fast_env import FastOvercookedEnv
from nn_policy import NumpyRecurrentActor
import kitchen_core as kc
import rl_rollout_planner as rp


def search(task):
    m,seed=task
    env=FastOvercookedEnv(m)
    obs=env.reset(np.random.default_rng(seed),random_spawn=False)
    for p in obs['players']:
        p['direction']=0
    geo=kc.get_map_geo(env.wall_map,env.objects)
    sim=rp.MicroSim(obs,geo)
    actors=[NumpyRecurrentActor(ROOT/'src'/name) for name in json.loads((ROOT/'src/config.json').read_text())['self_portfolio']]
    actions=''
    deliveries=[]
    while sim.rem:
        n=(36,40,44,32)[seed%4]
        plan,_=rp._plan_self_chunk(sim,geo,actors,chunk_len=n,lookahead=n+32,n_samples=18,seed=100000*seed+sim.rem)
        for x,y,*_ in plan:
            actions+=str(x)+str(y)
            if sim.step(x,y):
                deliveries.append(400-sim.rem)
    start=[y*geo.w+x for x,y in m['starts']]
    rec=dict(grid=m['grid'],start=start,actions=actions,score=len(deliveries),seed=seed,deliveries=deliveries)
    (WORK/f"rl_{m['id']}_{seed}.json").write_text(json.dumps(rec))
    print(m['id'],seed,len(deliveries),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=12)
    p.add_argument('--workers',type=int,default=10)
    args=p.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    maps=json.loads((ROOT/'public-maps.json').read_text())
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(search,[(m,i) for i in range(args.seeds) for m in maps]))
