"""20-second A/B test: pure actor_cross vs rl_cross_rollout=True against 2 strictly unseen RL partners."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from arena.maps import FAMILIES
from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
import rl_rollout_planner as rp


def _worker(args):
    m, ws, wc, wp, role, rl_ro = args
    a_s = NumpyRecurrentActor(ws)
    a_c = NumpyRecurrentActor(wc)
    a_p = NumpyRecurrentActor(wp)
    eps = 4
    envs = [FastOvercookedEnv(m) for _ in range(eps)]
    rand_sp = (m.get("source") == "generated")
    obs = [e.reset(np.random.default_rng(3000 + i), random_spawn=rand_sp, swap_starts=(i % 2 == 1)) for i, e in enumerate(envs)]
    rngs = [[np.random.default_rng(4000 + 2 * i + r) for i in range(eps)] for r in (0, 1)]
    trs = [[kc.EpisodeTracker(r) for _ in range(eps)] for r in (0, 1)]
    hs = a_s.init_hidden(eps); hc = a_c.init_hidden(eps); hp = a_p.init_hidden(eps)
    ctrls = [rp.DualEpisodeController(role, i, a_s, a_c, use_rollout=True, horizon=24, prior_weight=0.22,
                                      self_rollout=False, rl_cross_rollout=rl_ro) for i in range(eps)]
    soups = np.zeros(eps)
    t_inf = 0.0
    for _ in range(400):
        acts = [None, None]
        for r in (0, 1):
            if r == role:
                ts = time.perf_counter()
                oa = np.empty((eps, kc.OBS_DIM), dtype=np.float32)
                va = np.empty((eps, kc.NUM_MACRO_ACTIONS), dtype=np.bool_)
                meta = []
                for i in range(eps):
                    f, v, tg, geo, pot = kc.extract_state_and_targets(obs[i], r, trs[r][i])
                    oa[i] = f; va[i] = v; meta.append((tg, geo, pot))
                lgs, hs = a_s.step(oa, va, hs)
                lgc, hc = a_c.step(oa, va, hc)
                acts[r] = [ctrls[i].choose_action(obs[i], meta[i][1], trs[r][i], meta[i][0], meta[i][2],
                                                  a_s, a_c, lgs[i], hs[i], lgc[i], hc[i], va[i], oa[i], rngs[r][i])
                           for i in range(eps)]
                t_inf += time.perf_counter() - ts
            else:
                oa = np.empty((eps, kc.OBS_DIM), dtype=np.float32)
                va = np.empty((eps, kc.NUM_MACRO_ACTIONS), dtype=np.bool_)
                meta = []
                for i in range(eps):
                    f, v, tg, geo, pot = kc.extract_state_and_targets(obs[i], r, trs[r][i])
                    oa[i] = f; va[i] = v; meta.append((tg, geo, pot))
                mas, hp = a_p.act_greedy_or_sample(oa, va, hp, temperature=0.15, rngs=rngs[r])
                acts[r] = [kc.execute_macro_action(mas[i], obs[i], r, meta[i][0], meta[i][1], meta[i][2], trs[r][i], rngs[r][i]) for i in range(eps)]
        next_obs = []
        for i, e in enumerate(envs):
            o, rw, _, _ = e.step(acts[0][i], acts[1][i])
            soups[i] += rw; next_obs.append(o)
        obs = next_obs
    return m["family"], m["id"], float(soups.mean()), t_inf * 4.0


def load_w(p):
    with np.load(ROOT / p, allow_pickle=False) as w:
        return {k: np.asarray(w[k], dtype=np.float32) for k in w.files}


if __name__ == "__main__":
    maps = json.loads((ROOT / "public-maps.json").read_text())
    ws = load_w("runs/v3_full_s42/best_weights.npz")
    wc = load_w("runs/v4_cross_spec/ckpt_u200.npz")
    wps = [load_w("runs/baseline_s101/best_weights.npz"), load_w("runs/v2_base_s42/best_weights.npz")]

    for rl_ro in (False, True):
        tasks = [(m, ws, wc, wp, r, rl_ro) for m in maps for wp in wps for r in (0, 1)]
        with mp.get_context("spawn").Pool(8) as pool:
            res = pool.map(_worker, tasks)
        by_map = {}
        max_t16 = 0.0
        for fam, mid, sc, t16 in res:
            by_map.setdefault((fam, mid), []).append(sc)
            max_t16 = max(max_t16, t16)
        by_fam = {f: [] for f in FAMILIES}
        for (fam, mid), vs in by_map.items():
            by_fam[fam].append(np.mean(vs))
        mean_f = float(np.mean([np.mean(v) for v in by_fam.values()]))
        print(f"rl_cross_rollout={str(rl_ro):5s} | unseen_RL_cross={mean_f:6.3f} | max_est16={max_t16:5.1f}s | " +
              " ".join(f"{f[:4]}:{np.mean(by_fam[f]):.2f}" for f in FAMILIES))
