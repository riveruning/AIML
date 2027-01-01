"""Offline dynamic programming over public MAPPO rollout transitions."""
import argparse
import json
from functools import partial
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from rollout_bank import ROOT, WORK, FastOvercookedEnv, kc, rp, np


def stitch(m, folders=(), beam=500):
    env=FastOvercookedEnv(m)
    obs=env.reset(np.random.default_rng(0),random_spawn=False)
    geo=kc.get_map_geo(env.wall_map,env.objects)
    initial=rp.MicroSim(obs,geo)
    initial.dir=[0,0]
    pots=geo.pots
    def key(s,rev=False):
        return (tuple(s.pos[rev]),tuple(s.pos[not rev]),s.inv[rev],s.inv[not rev],
                tuple(max(20,s.pot_timers[y][x]) for x,y in pots),
                tuple(s.objects[y][x] for x,y in geo.counters))

    # Each edge ends at the next pair of actions. Only a successful scoop
    # depends on the numeric value of a cooking timer.
    graph=defaultdict(set)
    sources = [WORK/f"rl_{m['id']}_{seed}.json" for seed in range(16)]
    for folder in folders:
        sources.extend(sorted(folder.glob(m['id']+'_*.json')))
    for path in sources:
        data=json.loads(path.read_text())
        s=initial.clone()
        seq=list(map(int,data['actions']))
        for a,b in zip(seq[::2],seq[1::2]):
            prev=key(s)
            rev=key(s,True)
            da=s.dir[0] if a==5 else -1
            db=s.dir[1] if b==5 else -1
            u,v=s.inv
            s.step(a,b)
            graph[prev].add((a,b,da,db,s.inv[0],s.inv[1]))
            graph[rev].add((b,a,db,da,s.inv[1],s.inv[0]))

    levels=[{} for _ in range(402)]
    levels[0][initial.state_key()]=(0,0,initial,b'')
    best=(0,0,b'')
    for t in range(400):
        rows=list(levels[t].values())
        levels[t].clear()
        if len(rows)>beam:
            rows.sort(key=lambda v:v[0]*20+rp._terminal_potential(v[2]),reverse=True)
            rows=rows[:beam]
        for n,early,s,path in rows:
            for a,b,d0,d1,i,j in sorted(graph.get(key(s),())):
                q=s.clone()
                tail=path
                if (a==5 and d0!=s.dir[0]) or (b==5 and d1!=s.dir[1]):
                    x=d0 if a==5 else 4
                    y=d1 if b==5 else 4
                    q.step(x,y)
                    tail+=bytes((x,y))
                delivered=int(q.step(a,b))
                if q.inv[0]!=i or q.inv[1]!=j:
                    continue
                tail+=bytes((a,b))
                when=len(tail)//2
                count=n+delivered
                value=early-when*delivered
                if when<=400 and (count,value) > best[:2]:
                    best=count,value,tail
                if when>=400: continue
                k=q.state_key()
                old=levels[when].get(k)
                if old is None or (count,value)>old[:2]:
                    levels[when][k]=(count,value,q,tail)
    actions=''.join(map(str,best[2]))
    print(m['id'],best[:2],len(actions)//2,flush=True)
    return dict(grid=m['grid'],starts=m['starts'],actions=actions)


if __name__=='__main__':
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--folders", type=Path, nargs="*", default=[])
    parser.add_argument("--beam", type=int, default=500)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=WORK/"routes.json")
    args=parser.parse_args()
    maps=json.loads((ROOT/'public-maps.json').read_text())
    with ProcessPoolExecutor(args.workers) as pool:
        results=list(pool.map(partial(stitch,folders=args.folders,beam=args.beam),maps))
    args.out.write_text(json.dumps(results))
