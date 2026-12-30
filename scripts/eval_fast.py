"""Ultra-fast bit-exact 3-track evaluation using FastOvercookedEnv (~4s for full 3-track bench!)."""
import json, sys, time
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4_ROOT / "src"))
sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from arena.maps import FAMILIES, generate
from policy_lib import greedy
from fast_env import FastOvercookedEnv
import kitchen_core as kc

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
    return [generate(fam, s, name=f"val-{fam}-{s}") for fam in FAMILIES for s in HELD_OUT_SEEDS[fam]]


class GreedyAgent:
    def __init__(self, style="balanced"):
        self.style = style

    def reset(self, episode_seeds, role):
        self.role = role
        self.rng = [np.random.default_rng(int(s)) for s in episode_seeds]

    def act_batch(self, observations):
        return [greedy(ob, self.role, r, self.style) for ob, r in zip(observations, self.rng)]


class RandomMacroAgent:
    """Uniform random over valid macro-actions (untrained RL initialization check)."""

    def reset(self, episode_seeds, role):
        self.role = role
        self.rng = [np.random.default_rng(int(s)) for s in episode_seeds]
        self.trackers = [kc.EpisodeTracker(role) for _ in episode_seeds]

    def act_batch(self, observations):
        out = []
        for ob, r, tr in zip(observations, self.rng, self.trackers):
            _, valid, targets, geo, prev_ot = kc.extract_state_and_targets(ob, self.role, tr)
            choices = np.flatnonzero(valid)
            ma = int(r.choice(choices))
            out.append(kc.execute_macro_action(ma, ob, self.role, targets, geo, prev_ot, tr, r))
        return out


class SanityMacroAgent:
    """Simple rule over macro-actions ONLY to sanity-check all 16 macro-actions & motion planner."""

    def reset(self, episode_seeds, role):
        self.role = role
        self.rng = [np.random.default_rng(int(s)) for s in episode_seeds]
        self.trackers = [kc.EpisodeTracker(role) for _ in episode_seeds]

    def act_batch(self, observations):
        out = []
        for ob, r, tr in zip(observations, self.rng, self.trackers):
            f, valid, targets, geo, prev_ot = kc.extract_state_and_targets(ob, self.role, tr)
            inv = int(ob["players"][self.role]["inventory"])
            ot_inv = int(ob["players"][1 - self.role]["inventory"])
            n_unfilled = f[60] * 2.0
            n_cook = f[61] * 2.0
            n_ready = f[62] * 2.0
            can_P = f[6] > 0.5
            sh_onions = f[84] * 4.0
            sh_plates = f[85] * 4.0

            if inv == 9:
                if valid[kc.ACT_DELIVER_SOUP]:
                    ma = kc.ACT_DELIVER_SOUP
                elif valid[kc.ACT_DROP_HANDOFF_SOUP]:
                    ma = kc.ACT_DROP_HANDOFF_SOUP
                else:
                    ma = kc.ACT_YIELD_WAIT
            elif inv == 5:
                if valid[kc.ACT_SCOOP_POT_A]:
                    ma = kc.ACT_SCOOP_POT_A
                elif not can_P and valid[kc.ACT_DROP_HANDOFF_PLATE]:
                    ma = kc.ACT_DROP_HANDOFF_PLATE
                elif valid[kc.ACT_DROP_CLEAR]:
                    ma = kc.ACT_DROP_CLEAR
                else:
                    ma = kc.ACT_YIELD_WAIT
            elif inv == 3:
                if valid[kc.ACT_PUT_POT_A]:
                    ma = kc.ACT_PUT_POT_A
                elif not can_P and valid[kc.ACT_DROP_HANDOFF_POT]:
                    ma = kc.ACT_DROP_HANDOFF_POT
                elif valid[kc.ACT_STAGE_POT]:
                    ma = kc.ACT_STAGE_POT
                elif valid[kc.ACT_DROP_CLEAR]:
                    ma = kc.ACT_DROP_CLEAR
                else:
                    ma = kc.ACT_YIELD_WAIT
            else:  # inv == 1
                if valid[kc.ACT_PICK_SOUP_CNT]:
                    ma = kc.ACT_PICK_SOUP_CNT
                elif can_P and (n_ready > 0 or (n_cook > 0 and f[44] < 0.45)) and ot_inv != 5 and (valid[kc.ACT_PICK_PLATE_CNT] or valid[kc.ACT_PICK_PLATE_PILE]):
                    ma = kc.ACT_PICK_PLATE_CNT if (valid[kc.ACT_PICK_PLATE_CNT] and f[67] <= f[66] + 0.1) else (kc.ACT_PICK_PLATE_PILE if valid[kc.ACT_PICK_PLATE_PILE] else kc.ACT_PICK_PLATE_CNT)
                elif not can_P and (n_ready > 0 or n_cook > 0) and sh_plates < 1 and ot_inv != 5 and valid[kc.ACT_PICK_PLATE_PILE]:
                    ma = kc.ACT_PICK_PLATE_PILE
                elif n_unfilled > 0 and (valid[kc.ACT_PICK_ONION_CNT] or valid[kc.ACT_PICK_ONION_PILE]):
                    if can_P:
                        ma = kc.ACT_PICK_ONION_CNT if (valid[kc.ACT_PICK_ONION_CNT] and f[65] <= f[64] + 0.15) else (kc.ACT_PICK_ONION_PILE if valid[kc.ACT_PICK_ONION_PILE] else kc.ACT_PICK_ONION_CNT)
                    else:
                        ma = kc.ACT_PICK_ONION_PILE if (sh_onions < 3 and valid[kc.ACT_PICK_ONION_PILE]) else kc.ACT_YIELD_WAIT
                elif can_P and (n_ready > 0 or n_cook > 0) and (valid[kc.ACT_PICK_PLATE_CNT] or valid[kc.ACT_PICK_PLATE_PILE]):
                    ma = kc.ACT_PICK_PLATE_CNT if valid[kc.ACT_PICK_PLATE_CNT] else kc.ACT_PICK_PLATE_PILE
                else:
                    ma = kc.ACT_YIELD_WAIT

            out.append(kc.execute_macro_action(ma, ob, self.role, targets, geo, prev_ot, tr, r))
        return out


def run_fast_condition(spec, agent0, agent1, episodes=8, base_seed=100, swap_starts=True):
    envs = [FastOvercookedEnv(spec) for _ in range(episodes)]
    obs = [e.reset(np.random.default_rng(base_seed + i), swap_starts=(swap_starts and (i % 2 == 1))) for i, e in enumerate(envs)]
    agent0.reset([base_seed + 1000 + 2 * i for i in range(episodes)], 0)
    agent1.reset([base_seed + 1000 + 2 * i + 1 for i in range(episodes)], 1)
    soups = np.zeros(episodes, dtype=float)
    for _ in range(400):
        a0 = agent0.act_batch(obs)
        a1 = agent1.act_batch(obs)
        next_obs = []
        for i, e in enumerate(envs):
            o, r, _, _ = e.step(a0[i], a1[i])
            soups[i] += r
            next_obs.append(o)
        obs = next_obs
    return float(soups.mean())


def eval_fast(make_agent, episodes=8, partner_styles=("balanced", "delivery", "patient"), extra_partners=None, label=""):
    t0 = time.perf_counter()
    known = load_known_maps()
    transfer = load_transfer_maps()
    partners = {f"greedy_{s}": (lambda st=s: GreedyAgent(st)) for s in partner_styles}
    if extra_partners:
        partners.update(extra_partners)

    self_fam = {f: [] for f in FAMILIES}
    self_map = {}
    for m in known:
        sc = run_fast_condition(m, make_agent(), make_agent(), episodes=episodes, base_seed=2000, swap_starts=False)
        self_fam[m["family"]].append(sc)
        self_map[m["id"]] = sc
    m_self = float(np.mean([np.mean(self_fam[f]) for f in FAMILIES]))

    cross_fam = {f: [] for f in FAMILIES}
    cross_map = {}
    for m in known:
        ps = []
        for pn, pm in partners.items():
            s0 = run_fast_condition(m, make_agent(), pm(), episodes=episodes, base_seed=3000, swap_starts=True)
            s1 = run_fast_condition(m, pm(), make_agent(), episodes=episodes, base_seed=4000, swap_starts=True)
            ps.append(0.5 * (s0 + s1))
        cross_fam[m["family"]].append(float(np.mean(ps)))
        cross_map[m["id"]] = float(np.mean(ps))
    m_cross = float(np.mean([np.mean(cross_fam[f]) for f in FAMILIES]))

    trans_fam = {f: [] for f in FAMILIES}
    for m in transfer:
        ss = run_fast_condition(m, make_agent(), make_agent(), episodes=episodes, base_seed=5000, swap_starts=False)
        ps = []
        for pn, pm in partners.items():
            s0 = run_fast_condition(m, make_agent(), pm(), episodes=episodes, base_seed=6000, swap_starts=True)
            s1 = run_fast_condition(m, pm(), make_agent(), episodes=episodes, base_seed=7000, swap_starts=True)
            ps.append(0.5 * (s0 + s1))
        trans_fam[m["family"]].append(0.5 * ss + 0.5 * float(np.mean(ps)))
    m_trans = float(np.mean([np.mean(trans_fam[f]) for f in FAMILIES]))

    B = (2.0 * m_self + 3.0 * m_cross + 2.0 * m_trans) / 7.0
    dt = time.perf_counter() - t0
    print(f"[{label:18s}] B={B:6.3f} | self={m_self:6.3f} cross={m_cross:6.3f} trans={m_trans:6.3f} | ({dt:.1f}s)")
    print("  fam (self/cross/trans):", " | ".join(
        f"{f}:{np.mean(self_fam[f]):.1f}/{np.mean(cross_fam[f]):.1f}/{np.mean(trans_fam[f]):.1f}" for f in FAMILIES
    ))
    print("  known maps:", " ".join(f"{m['id']}={self_map[m['id']]:.1f}/{cross_map[m['id']]:.1f}" for m in known))
    return dict(B=B, self=m_self, cross=m_cross, transfer=m_trans, self_map=self_map, cross_map=cross_map)


if __name__ == "__main__":
    eval_fast(SanityMacroAgent, episodes=4, label="sanity_macro")
