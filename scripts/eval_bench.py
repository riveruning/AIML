"""Exact LAB4 3-track hierarchical benchmark matching lab4.pdf scoring rules."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4_ROOT / "src"))

from arena.engine import Engine
from arena.maps import FAMILIES, generate
from policy_lib import greedy

HELD_OUT_SEEDS = {
    "open": [1001, 1002],
    "ring": [1101, 1102],
    "bottleneck": [1201, 1202],
    "handoff": [1301, 1302],
    "multiroom": [1401, 1402],
}


def load_known_maps():
    return json.loads((LAB4_ROOT / "public-maps.json").read_text(encoding="utf-8"))


def load_transfer_maps():
    maps = []
    for fam in FAMILIES:
        for s in HELD_OUT_SEEDS[fam]:
            maps.append(generate(fam, s, name=f"val-{fam}-{s}"))
    return maps


class GreedyWrapper:
    def __init__(self, style="balanced"):
        self.style = style

    def reset(self, episode_seeds, role):
        self.role = role
        self.rng = [np.random.default_rng(int(s)) for s in episode_seeds]

    def act_batch(self, observations):
        return [greedy(ob, self.role, r, self.style) for ob, r in zip(observations, self.rng)]


class RandomWrapper:
    def reset(self, episode_seeds, role):
        self.role = role
        self.rng = [np.random.default_rng(int(s)) for s in episode_seeds]

    def act_batch(self, observations):
        return [int(r.integers(0, 6)) for r in self.rng]


def run_condition(engine, spec, agent0, agent1, episodes=16, base_seed=100, swap_starts=True):
    case = dict(
        env_seeds=[base_seed + i for i in range(episodes)],
        random_spawn=(spec["source"] == "generated"),
        swap_starts=swap_starts,
    )
    obs = engine.reset(case)
    agent0.reset([base_seed + 1000 + 2 * i for i in range(episodes)], 0)
    agent1.reset([base_seed + 1000 + 2 * i + 1 for i in range(episodes)], 1)
    soups = np.zeros(episodes, dtype=float)
    t0_inf = 0.0
    t1_inf = 0.0
    max_batch_s = 0.0
    for _ in range(400):
        ts = time.perf_counter()
        a0 = agent0.act_batch(obs)
        dt0 = time.perf_counter() - ts
        t0_inf += dt0
        max_batch_s = max(max_batch_s, dt0)

        ts = time.perf_counter()
        a1 = agent1.act_batch(obs)
        dt1 = time.perf_counter() - ts
        t1_inf += dt1
        max_batch_s = max(max_batch_s, dt1)

        obs, r, _ = engine.step(a0, a1)
        soups += r
    return dict(
        mean=float(soups.mean()),
        std=float(soups.std()),
        zero_rate=float((soups == 0).mean()),
        soups=soups.tolist(),
        t0_inf=t0_inf,
        t1_inf=t1_inf,
        max_batch_s=max_batch_s,
    )


def evaluate_policy(make_agent, episodes=8, partner_styles=("balanced", "delivery", "patient"),
                    extra_partners=None, verbose=True):
    """
    Evaluate make_agent() on all 3 tracks and compute exact hierarchical B.
    extra_partners: dict[name, callable -> agent]
    """
    known = load_known_maps()
    transfer = load_transfer_maps()
    partners = {f"greedy_{s}": (lambda st=s: GreedyWrapper(st)) for s in partner_styles}
    if extra_partners:
        partners.update(extra_partners)

    known_engines = {m["id"]: Engine(m) for m in known}
    transfer_engines = {m["id"]: Engine(m) for m in transfer}

    # Track 1: Self-play on 10 known maps
    self_by_fam = {f: [] for f in FAMILIES}
    self_details = {}
    max_cond_time = 0.0
    max_batch_time = 0.0
    total_agent_inf_s = 0.0
    zero_rates = []

    for m in known:
        res = run_condition(known_engines[m["id"]], m, make_agent(), make_agent(),
                            episodes=episodes, base_seed=2000, swap_starts=False)
        self_by_fam[m["family"]].append(res["mean"])
        self_details[m["id"]] = res
        max_cond_time = max(max_cond_time, res["t0_inf"] + res["t1_inf"])
        max_batch_time = max(max_batch_time, res["max_batch_s"])
        total_agent_inf_s += res["t0_inf"] + res["t1_inf"]
        zero_rates.append(res["zero_rate"])

    m_self = float(np.mean([np.mean(self_by_fam[f]) for f in FAMILIES]))

    # Track 2: Cross-play on 10 known maps x partners x roles
    cross_by_fam = {f: [] for f in FAMILIES}
    cross_details = {}
    for m in known:
        p_scores = []
        cross_details[m["id"]] = {}
        for pname, pmake in partners.items():
            r0 = run_condition(known_engines[m["id"]], m, make_agent(), pmake(),
                               episodes=episodes, base_seed=3000, swap_starts=True)
            r1 = run_condition(known_engines[m["id"]], m, pmake(), make_agent(),
                               episodes=episodes, base_seed=4000, swap_starts=True)
            score = 0.5 * (r0["mean"] + r1["mean"])
            p_scores.append(score)
            cross_details[m["id"]][pname] = dict(role0=r0["mean"], role1=r1["mean"], avg=score)
            max_cond_time = max(max_cond_time, r0["t0_inf"], r1["t1_inf"])
            max_batch_time = max(max_batch_time, r0["max_batch_s"], r1["max_batch_s"])
            total_agent_inf_s += r0["t0_inf"] + r1["t1_inf"]
            zero_rates.extend([r0["zero_rate"], r1["zero_rate"]])
        cross_by_fam[m["family"]].append(float(np.mean(p_scores)))

    m_cross = float(np.mean([np.mean(cross_by_fam[f]) for f in FAMILIES]))

    # Track 3: Transfer on 10 held-out generated maps (50% self + 50% cross)
    trans_by_fam = {f: [] for f in FAMILIES}
    trans_details = {}
    for m in transfer:
        r_self = run_condition(transfer_engines[m["id"]], m, make_agent(), make_agent(),
                               episodes=episodes, base_seed=5000, swap_starts=False)
        p_scores = []
        p_dict = {}
        for pname, pmake in partners.items():
            r0 = run_condition(transfer_engines[m["id"]], m, make_agent(), pmake(),
                               episodes=episodes, base_seed=6000, swap_starts=True)
            r1 = run_condition(transfer_engines[m["id"]], m, pmake(), make_agent(),
                               episodes=episodes, base_seed=7000, swap_starts=True)
            sc = 0.5 * (r0["mean"] + r1["mean"])
            p_scores.append(sc)
            p_dict[pname] = sc
            max_cond_time = max(max_cond_time, r0["t0_inf"], r1["t1_inf"])
            max_batch_time = max(max_batch_time, r0["max_batch_s"], r1["max_batch_s"])
            total_agent_inf_s += r0["t0_inf"] + r1["t1_inf"]
            zero_rates.extend([r0["zero_rate"], r1["zero_rate"]])
        m_map = 0.5 * r_self["mean"] + 0.5 * float(np.mean(p_scores))
        trans_by_fam[m["family"]].append(m_map)
        trans_details[m["id"]] = dict(self=r_self["mean"], cross=float(np.mean(p_scores)), total=m_map, partners=p_dict)
        max_cond_time = max(max_cond_time, r_self["t0_inf"] + r_self["t1_inf"])
        total_agent_inf_s += r_self["t0_inf"] + r_self["t1_inf"]
        zero_rates.append(r_self["zero_rate"])

    m_transfer = float(np.mean([np.mean(trans_by_fam[f]) for f in FAMILIES]))
    B = (2.0 * m_self + 3.0 * m_cross + 2.0 * m_transfer) / 7.0

    summary = dict(
        B=B,
        self=m_self,
        cross=m_cross,
        transfer=m_transfer,
        self_by_family={f: float(np.mean(self_by_fam[f])) for f in FAMILIES},
        cross_by_family={f: float(np.mean(cross_by_fam[f])) for f in FAMILIES},
        transfer_by_family={f: float(np.mean(trans_by_fam[f])) for f in FAMILIES},
        self_details={k: v["mean"] for k, v in self_details.items()},
        cross_details=cross_details,
        transfer_details=trans_details,
        max_cond_inf_s=max_cond_time,
        max_batch_inf_s=max_batch_time,
        total_agent_inf_s=total_agent_inf_s,
        zero_rate=float(np.mean(zero_rates)),
    )
    if verbose:
        print(f"\n=== EVALUATION SUMMARY (episodes={episodes}) ===")
        print(f"B = {B:.3f}  |  self = {m_self:.3f}  |  cross = {m_cross:.3f}  |  transfer = {m_transfer:.3f}  |  zero = {100*np.mean(zero_rates):.1f}%")
        print(f"Max cond inf time: {max_cond_time:.2f}s (limit 120s), max batch: {max_batch_time*1000:.2f}ms (limit 5000ms), total agent inf: {total_agent_inf_s/60.0:.2f}m")
        print("By family (self / cross / transfer):")
        for f in FAMILIES:
            print(f"  {f:10s}: {summary['self_by_family'][f]:6.2f} / {summary['cross_by_family'][f]:6.2f} / {summary['transfer_by_family'][f]:6.2f}")
        print("Known maps (self / cross_avg):")
        for m in known:
            mid = m["id"]
            cavg = np.mean([v["avg"] for v in cross_details[mid].values()])
            print(f"  {mid:18s} ({m['family']:10s}): self={self_details[mid]['mean']:6.2f}  cross={cavg:6.2f}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="greedy_balanced")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    if args.policy == "random":
        maker = RandomWrapper
    elif args.policy.startswith("greedy_"):
        st = args.policy.split("_", 1)[1]
        maker = lambda: GreedyWrapper(st)
    elif args.policy == "submission":
        from submission import Agent
        maker = lambda: Agent(str(LAB4_ROOT / "src"))
    else:
        raise ValueError(args.policy)

    res = evaluate_policy(maker, episodes=args.episodes)
    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=2), encoding="utf-8")
