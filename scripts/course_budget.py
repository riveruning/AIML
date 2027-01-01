"""Full local 120-condition test with the course Engine and isolated CPU agents.

Requires JaxMARL at the version named in lab4.tex, a local NumPy 2.2.6
directory for the student worker and the extracted student archive. Model
startup and inference include JSON pipe transport. Partners are local proxies.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def pin_cpu():
    if sys.platform == "win32":
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.GetCurrentProcess.restype = ctypes.c_void_p
        proc = ctypes.c_void_p(api.GetCurrentProcess())
        mask = ctypes.c_size_t()
        system = ctypes.c_size_t()
        if not api.GetProcessAffinityMask(proc, ctypes.byref(mask), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        one = mask.value & -mask.value
        if not api.SetProcessAffinityMask(proc, ctypes.c_size_t(one)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not api.GetProcessAffinityMask(proc, ctypes.byref(mask), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        assert mask.value == one
    else:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        assert len(os.sched_getaffinity(0)) == 1


def peak_bytes():
    if sys.platform == "win32":
        # PROCESS_MEMORY_COUNTERS. The third field is PeakWorkingSetSize.
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                        ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t*7)]
        ctr = Counters()
        ctr.cb = ctypes.sizeof(ctr)
        pid = ctypes.c_void_p(-1)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(pid, ctypes.byref(ctr), ctr.cb):
            raise OSError("Cannot read own peak RSS")
        return ctr.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def worker(src, lib):
    pin_cpu()
    sys.path[:0] = [str(src), str(lib)]
    # Test a grader host which already imported NumPy.
    import numpy as np
    from submission import Agent
    assert np.__version__ == "2.2.6"
    assert Path(np.__file__).resolve().is_relative_to(lib)
    for name in ("submission","nn_policy","rl_rollout_planner","kitchen_core","route_policy"):
        assert Path(sys.modules[name].__file__).resolve().parent == src
    init = json.loads(input())
    team = []
    for role,seeds in init:
        agent = Agent(src)
        agent.reset(seeds,role)
        team.append(agent)
    print("ready",flush=True)
    for _ in range(400):
        obs = json.loads(input())
        moves = [a.act_batch(obs) for a in team]
        assert all(len(m)==16 and all(type(x) is int and 0<=x<=5 for x in m) for m in moves)
        print(json.dumps(moves),flush=True)
    print(peak_bytes(),flush=True)


def condition(src, lib, engine, task):
    import numpy as np
    from policy_lib import greedy
    from partner_bots import FrozenRLBot
    from nn_policy import NumpyRecurrentActor
    start = time.perf_counter()
    spec,style,role,seed,n = task
    own = style=="self"
    case = dict(env_seeds=list(range(seed,seed+n)), random_spawn=spec["source"]=="generated",
                swap_starts=not own)
    obs = engine.reset(case)
    roles = [0,1] if own else [role]
    init = [(r,[seed+1000+2*i+r for i in range(n)]) for r in roles]
    rng = [np.random.default_rng(seed+5000+i) for i in range(n)]
    bots = []
    if style in ("frozen","noisy"):
        noisy=style=="noisy"
        actor=NumpyRecurrentActor(src/("cross_weights.npz" if noisy else "port_weights_1.npz"))
        for i in range(n):
            bot=FrozenRLBot(actor,temperature=0.7 if noisy else 0.45,extra_noise=0.08 if noisy else 0.)
            bot.reset(seed+5000+i,1-role)
            bots.append(bot)
    total = peak = 0.
    orders = np.zeros(n)
    t0=time.perf_counter()
    cmd=[sys.executable,"-I","-S","-B",__file__,"--child","--src",str(src),"--numpy-dir",str(lib)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,cwd=src) as child:
        print(json.dumps(init),file=child.stdin,flush=True)
        assert child.stdout.readline().strip()=="ready", "Student worker did not initialize"
        init_wall=time.perf_counter()-t0
        for t in range(400):
            t0=time.perf_counter()
            print(json.dumps(obs,separators=(",",":")),file=child.stdin,flush=True)
            moves=json.loads(child.stdout.readline())
            dt=time.perf_counter()-t0
            total+=dt
            peak=max(peak,dt)
            if not own:
                if bots:
                    other=[b.act(o) for b,o in zip(bots,obs)]
                else:
                    other=[greedy(o,1-role,r,style) for o,r in zip(obs,rng)]
                moves.insert(1-role,other)
            obs,rew,_=engine.step(*moves)
            orders+=rew
        rss=int(child.stdout.readline())
        assert child.wait(timeout=30)==0
    return dict(map=spec["id"],family=spec["family"],style=style,role=role,seed=seed,
                orders=orders.astype(int).tolist(),peak_wall=peak,init_wall=init_wall,
                agent_wall=total,condition_wall=time.perf_counter()-start,peak_bytes=rss)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--src",type=Path,required=True)
    p.add_argument("--numpy-dir",type=Path,required=True)
    p.add_argument("--sim-path",nargs="*",type=Path,default=[])
    p.add_argument("--output",type=Path)
    p.add_argument("--seed",type=int,default=58000)
    p.add_argument("--child",action="store_true")
    p.add_argument("--limit",type=int,default=120)
    args=p.parse_args()
    src,lib=args.src.resolve(),args.numpy_dir.resolve()
    if args.child:
        worker(src,lib)
        return
    start=time.perf_counter()
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(x.resolve()) for x in args.sim_path]+[str(root/"scripts"),str(root/"src")]
    from budget_eval import tasks
    from compare_paired import read_rows,scores
    jobs=sorted(tasks(args.seed),key=lambda z:z[0]['id'])[:args.limit]
    from arena.engine import Engine
    import jax
    import numpy as np
    print("host",np.__version__,jax.__version__,jax.devices(),flush=True)
    layout=None
    with args.output.open("x",encoding="utf-8") as f:
        for i,task in enumerate(jobs):
            if task[0]["id"]!=layout:
                layout=task[0]["id"]
                jax.clear_caches()
                engine=Engine(task[0])
            row=condition(src,lib,engine,task)
            print(json.dumps(row),file=f,flush=True)
            if i%10==9:
                print(i+1,layout,round(time.perf_counter()-start,1),flush=True)
    elapsed=time.perf_counter()-start
    rows=read_rows(args.output)
    print("elapsed",round(elapsed,3),"conditions",len(rows))
    print("maxima",{k:max(r[k] for r in rows.values()) for k in
                    ("init_wall","agent_wall","peak_wall","condition_wall","peak_bytes")})
    if len(rows)==120:
        print("scores",scores(rows))
        assert elapsed < 1800
    assert all(r["init_wall"]<30 and r["agent_wall"]<120 and r["peak_wall"]<5 and
               r["peak_bytes"]<2*1024**3 for r in rows.values())


if __name__=="__main__":
    main()
