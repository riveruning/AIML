"""Benchmark new 2-stage Self-Play Beam (16 eps official Engine) + Real ReferenceAgent(mode='ppo') MLP teacher cross-play!"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arena.engine import Engine
from arena.maps import FAMILIES
from eval_bench import run_condition
from policy_lib import ReferenceAgent
from submission import Agent


def _run_self(m):
    eng = Engine(m)
    res = run_condition(eng, m, Agent(str(ROOT / "src")), Agent(str(ROOT / "src")),
                        episodes=16, base_seed=2000, swap_starts=False)
    return ("self", m["id"], m["family"], res["mean"], res["t0_inf"] + res["t1_inf"], res["max_batch_s"])


def _run_mlp(args):
    m, role = args
    eng = Engine(m)
    ag = Agent(str(ROOT / "src"))
    ref = ReferenceAgent(ROOT / "runs/mlp_teacher_s101")
    if role == 0:
        res = run_condition(eng, m, ag, ref, episodes=16, base_seed=3000, swap_starts=True)
        inf_t = res["t0_inf"]
    else:
        res = run_condition(eng, m, ref, ag, episodes=16, base_seed=4000, swap_starts=True)
        inf_t = res["t1_inf"]
    gr_pct = float(np.mean([c.partner_is_greedy for c in ag.controllers]))
    idle_r = float(np.mean([t.ot_idle_steps / max(t.steps, 1) for t in ag.trackers]))
    return ("mlp", m["id"], m["family"], role, res["mean"], inf_t, res["max_batch_s"], gr_pct, idle_r, res["zero_rate"])


if __name__ == "__main__":
    known = json.loads((ROOT / "public-maps.json").read_text())
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(10) as pool:
        s_res = pool.map(_run_self, known)
        m_res = pool.map(_run_mlp, [(m, r) for m in known for r in (0, 1)])

    print(f"=== NEW 2-STAGE 76-STEP SELF-PLAY BEAM (16 eps Official Engine, wall={time.perf_counter()-t0:.1f}s) ===")
    sf = {f: [] for f in FAMILIES}
    tot_s_inf = 0.0
    for _, mid, fam, mn, inf_t, mb in s_res:
        sf[fam].append(mn)
        tot_s_inf += inf_t
        print(f"  {mid:18s} ({fam:10s}): mean={mn:5.2f} | inf={inf_t:5.2f}s | max_b={mb*1000:6.1f}ms")
    self_mean = float(np.mean([np.mean(v) for v in sf.values()]))
    print(f"  >>> SELF-PLAY FAMILY MEAN = {self_mean:.3f} (was 12.465!) | total 10-map inf = {tot_s_inf:.1f}s\n")

    print("=== REAL 2-LAYER TANH MLP PPO TEACHER CROSS-PLAY (ReferenceAgent mode='ppo') ===")
    mf = {f: [] for f in FAMILIES}
    by_m = {}
    tot_m_inf = 0.0
    for _, mid, fam, role, mn, inf_t, mb, gp, ir, zr in m_res:
        by_m.setdefault((mid, fam), {})[role] = (mn, inf_t, gp, ir, zr)
        tot_m_inf += inf_t
    for m in known:
        mid, fam = m["id"], m["family"]
        r0 = by_m[(mid, fam)][0]; r1 = by_m[(mid, fam)][1]
        avg = 0.5 * (r0[0] + r1[0])
        mf[fam].append(avg)
        print(f"  {mid:18s} ({fam:10s}): r0={r0[0]:5.2f} r1={r1[0]:5.2f} avg={avg:5.2f} | inf={0.5*(r0[1]+r1[1]):4.2f}s | is_gr={50*(r0[2]+r1[2]):4.1f}% | ot_idle={50*(r0[3]+r1[3]):4.1f}% | z={50*(r0[4]+r1[4]):4.1f}%")
    print(f"  >>> MLP-TEACHER FAMILY MEAN = {float(np.mean([np.mean(v) for v in mf.values()])):.3f} | total 20-cond inf = {tot_m_inf:.1f}s")
