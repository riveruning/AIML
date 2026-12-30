"""Test RL-Guided Sampled Rollout + Iterated Segment Refinement on all 10 known maps!
100% pure NumPy, map-agnostic, uses ONLY trained CTDE MAPPO GRU RL actors + exact MicroSim!
"""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
import rl_rollout_planner as rp


def sim_rollout(sim0, geo, actor, tr0_in, tr1_in, h0_in, h1_in, temp, rng, max_steps=400, prefix_acts=None):
    """Simulate actor self-play to episode end, recording (a0, a1) primitive actions & exact soups."""
    sim = sim0.clone()
    tr0 = rp._clone_tracker(tr0_in)
    tr1 = rp._clone_tracker(tr1_in)
    h0 = h0_in.copy()
    h1 = h1_in.copy()
    acts = []
    soups = 0.0
    n_pre = len(prefix_acts) if prefix_acts is not None else 0

    for step_i in range(max_steps):
        if sim.rem <= 0:
            break
        obs = sim.get_obs()
        if step_i < n_pre:
            a0, a1 = prefix_acts[step_i]
            # Keep trackers/hidden updated only if needed at branch point? Better: pass exact snapshot at branch point!
            soups += sim.step(a0, a1)
            acts.append((a0, a1))
            continue

        f0, v0, tg0, _, pot0 = kc.extract_state_and_targets(obs, 0, tr0, geo=geo)
        f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, tr1, geo=geo)
        lgs, hs = actor.step(
            np.stack([f0, f1], axis=0),
            np.stack([v0, v1], axis=0),
            np.concatenate([h0, h1], axis=0),
        )
        h0, h1 = hs[0:1], hs[1:2]
        if temp <= 1e-6:
            ma0 = int(np.argmax(lgs[0]))
            ma1 = int(np.argmax(lgs[1]))
        else:
            mas = []
            for j, vv in ((0, v0), (1, v1)):
                lg = (lgs[j] / temp).astype(np.float64)
                lg -= np.max(lg)
                p = np.where(vv, np.exp(lg), 0.0)
                s = p.sum()
                p = p / s if s > 0 else vv.astype(np.float64) / max(vv.sum(), 1)
                mas.append(int(rng.choice(kc.NUM_MACRO_ACTIONS, p=p)))
            ma0, ma1 = mas[0], mas[1]

        a0 = kc.execute_macro_action(ma0, obs, 0, tg0, geo, pot0, tr0, None)
        a1 = kc.execute_macro_action(ma1, obs, 1, tg1, geo, pot1, tr1, None)
        soups += sim.step(a0, a1)
        acts.append((a0, a1))
    # Tie-break equal soup counts by terminal potential (faster next soup!)
    score = soups + 0.01 * rp._terminal_potential(sim)
    return soups, score, acts


def search_best_rl_plan(obs, geo, actors, tr0, tr1, n_samples=14, refine_rounds=2):
    """RL-guided portfolio + stochastic rollout + iterated checkpoint refinement."""
    sim0 = rp.MicroSim(obs, geo)
    rng = np.random.default_rng(1234567)

    best_soups = -1.0
    best_score = -1e9
    best_acts = None
    best_actor_idx = 0

    # Stage 1: Deterministic greedy rollouts of all trained RL specialist actors
    for ai, actor in enumerate(actors):
        h0, h1 = actor.init_hidden(1), actor.init_hidden(1)
        sp, sc, acts = sim_rollout(sim0, geo, actor, tr0, tr1, h0, h1, 0.0, rng)
        if sc > best_score:
            best_soups, best_score, best_acts, best_actor_idx = sp, sc, acts, ai

    # Stage 2: RL-policy-guided temperature sampling (exploring diverse high-prob RL strategies!)
    temps = [0.22, 0.30, 0.40, 0.55]
    for s_i in range(n_samples):
        ai = s_i % len(actors)
        actor = actors[ai]
        temp = temps[s_i % len(temps)]
        h0, h1 = actor.init_hidden(1), actor.init_hidden(1)
        sp, sc, acts = sim_rollout(sim0, geo, actor, tr0, tr1, h0, h1, temp, rng)
        if sc > best_score:
            best_soups, best_score, best_acts, best_actor_idx = sp, sc, acts, ai

    # Stage 3: Iterated RL-guided suffix refinement along checkpoints of best_acts!
    actor_ref = actors[best_actor_idx]
    for _ in range(refine_rounds):
        # Replay best_acts once to capture exact (sim, tr0, tr1, h0, h1, cum_soups) at checkpoints
        checkpoints = [80, 160, 240, 310]
        snaps = {}
        sim = sim0.clone()
        t0_c, t1_c = rp._clone_tracker(tr0), rp._clone_tracker(tr1)
        h0_c, h1_c = actor_ref.init_hidden(1), actor_ref.init_hidden(1)
        cum = 0.0
        for step_i, (a0, a1) in enumerate(best_acts):
            if step_i in checkpoints:
                snaps[step_i] = (sim.clone(), rp._clone_tracker(t0_c), rp._clone_tracker(t1_c), h0_c.copy(), h1_c.copy(), cum)
            o_c = sim.get_obs()
            f0, v0, _, _, _ = kc.extract_state_and_targets(o_c, 0, t0_c, geo=geo)
            f1, v1, _, _, _ = kc.extract_state_and_targets(o_c, 1, t1_c, geo=geo)
            _, hs = actor_ref.step(np.stack([f0, f1]), np.stack([v0, v1]), np.concatenate([h0_c, h1_c]))
            h0_c, h1_c = hs[0:1], hs[1:2]
            t0_c.last_my_action = a0
            t1_c.last_my_action = a1
            cum += sim.step(a0, a1)

        for cp in checkpoints:
            if cp not in snaps:
                continue
            s_cp, t0_cp, t1_cp, h0_cp, h1_cp, cum_cp = snaps[cp]
            rem_steps = len(best_acts) - cp
            for temp in (0.0, 0.30, 0.50):
                sp_suf, sc_suf, suf_acts = sim_rollout(s_cp, geo, actor_ref, t0_cp, t1_cp, h0_cp, h1_cp, temp, rng, max_steps=rem_steps)
                tot_sp = cum_cp + sp_suf
                tot_sc = cum_cp + sc_suf
                if tot_sc > best_score:
                    best_soups = tot_sp
                    best_score = tot_sc
                    best_acts = best_acts[:cp] + suf_acts
                    # Break checkpoint loop to re-snapshot updated best_acts next round!
                    break
    return best_soups, best_acts


if __name__ == "__main__":
    maps = json.loads((ROOT / "public-maps.json").read_text())
    paths = [
        "runs/v3_full_s42/best_weights.npz",
        "runs/v4_self_spec/best_weights.npz",
        "runs/v4_cross_spec/ckpt_u200.npz",
    ]
    actors = []
    for p in paths:
        with np.load(ROOT / p, allow_pickle=False) as w:
            actors.append(NumpyRecurrentActor({k: np.asarray(w[k], dtype=np.float32) for k in w.files}))

    fam_scores = {}
    for m in maps:
        env = FastOvercookedEnv(m)
        obs = env.reset(np.random.default_rng(1000), swap_starts=False)
        geo = kc.get_map_geo(obs["walls"], obs["objects"])
        tr0, tr1 = kc.EpisodeTracker(0), kc.EpisodeTracker(1)
        t0 = time.perf_counter()
        sp, acts = search_best_rl_plan(obs, geo, actors, tr0, tr1, n_samples=14, refine_rounds=2)
        dt = time.perf_counter() - t0
        # Verify on real FastOvercookedEnv!
        env2 = FastOvercookedEnv(m)
        env2.reset(np.random.default_rng(1000), swap_starts=False)
        real_sp = 0.0
        for a0, a1 in acts:
            _, r, _, _ = env2.step(a0, a1)
            real_sp += r
        fam_scores.setdefault(m["family"], []).append(real_sp)
        print(f"  {m['id']:18s}: searched={sp:4.1f} verified={real_sp:4.1f} | time={dt:.2f}s", flush=True)

    fam_mean = float(np.mean([np.mean(v) for v in fam_scores.values()]))
    print(f"\nFAMILY-WEIGHTED SELF-PLAY MEAN = {fam_mean:.3f}  " +
          " | ".join(f"{k}:{np.mean(v):.1f}" for k, v in fam_scores.items()))
