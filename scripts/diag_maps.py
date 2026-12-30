"""Diagnose bottlenecks and deadlocks on weak maps for self-play and cross-play."""
import json
import sys
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4_ROOT / "src"))
sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
from partner_bots import GreedyBot

MACRO_NAMES = [
    "PICK_O_PILE", "PICK_O_CNT", "PICK_B_PILE", "PICK_B_CNT", "PICK_S_CNT",
    "PUT_POT_A", "PUT_POT_B", "DROP_HO_P", "DROP_CLR", "SCOOP_A", "SCOOP_B",
    "DROP_HO_B", "DELIVER", "DROP_HO_S", "STAGE_POT", "YIELD"
]


def load_weights(p):
    with np.load(p, allow_pickle=False) as w:
        return {k: np.asarray(w[k], dtype=np.float32) for k in w.files}


def trace_map(spec, actor, partner_mode="self", seed=100):
    rng = np.random.default_rng(seed)
    env = FastOvercookedEnv(spec)
    obs = env.reset(rng, random_spawn=False, swap_starts=False)
    tr = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
    hs = [actor.init_hidden(1), actor.init_hidden(1)]
    bot = GreedyBot("balanced") if partner_mode == "greedy" else None
    if bot:
        bot.reset(seed + 777, 1)

    soups = 0
    stuck_steps = [0, 0]
    same_pos_streak = [0, 0]
    prev_pos = [None, None]
    macro_counts = [{}, {}]
    events = []

    for t in range(400):
        f0, v0, tg0, geo, pot0 = kc.extract_state_and_targets(obs, 0, tr[0])
        f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, tr[1])
        feats, valids, targs, pots_p = (f0, f1), (v0, v1), (tg0, tg1), (pot0, pot1)
        acts = [4, 4]
        mas = [-1, -1]
        for r in (0, 1):
            if r == 1 and bot is not None:
                acts[r] = bot.act(obs)
            else:
                lg, hs[r] = actor.step(feats[r][None, :], valids[r][None, :], hs[r])
                ma = int(np.argmax(lg[0]))
                mas[r] = ma
                macro_counts[r][MACRO_NAMES[ma]] = macro_counts[r].get(MACRO_NAMES[ma], 0) + 1
                acts[r] = kc.execute_macro_action(ma, obs, r, targs[r], geo, pots_p[r], tr[r], rng)
        p0 = tuple(obs["players"][0]["position"])
        p1 = tuple(obs["players"][1]["position"])
        for r, p in enumerate((p0, p1)):
            if prev_pos[r] == p:
                same_pos_streak[r] += 1
            else:
                same_pos_streak[r] = 0
            if same_pos_streak[r] >= 8:
                stuck_steps[r] += 1
            prev_pos[r] = p

        obs, r_soup, _, info = env.step(acts[0], acts[1])
        soups += int(r_soup)
        if r_soup > 0:
            events.append(f"t={t}:SOUP#{soups}")
        if t in (15, 30, 50, 80, 120, 160, 200, 250, 300, 350):
            i0 = obs["players"][0]["inventory"]
            i1 = obs["players"][1]["inventory"]
            m0 = MACRO_NAMES[mas[0]] if mas[0] >= 0 else "GREEDY"
            m1 = MACRO_NAMES[mas[1]] if mas[1] >= 0 else "GREEDY"
            pots = [int(obs["pot_timers"][y, x]) for x, y in geo.pots]
            events.append(f"t={t}:p0={p0}(i{i0},{m0},a{acts[0]},s{tr[0].my_stuck},o{tr[0].osc_count}) p1={p1}(i{i1},{m1},a{acts[1]},s{tr[1].my_stuck},o{tr[1].osc_count}) pots={pots}")

    print(f"=== {spec['id']} ({partner_mode}) | soups={soups} | stuck8+={stuck_steps} ===")
    print("  R0 macros:", sorted(macro_counts[0].items(), key=lambda x: -x[1])[:6])
    if partner_mode == "self":
        print("  R1 macros:", sorted(macro_counts[1].items(), key=lambda x: -x[1])[:6])
    for ev in events[:14]:
        print("  ", ev)


if __name__ == "__main__":
    wp = Path(sys.argv[1]) if len(sys.argv) > 1 else (LAB4_ROOT / "runs/full_s42/latest_weights.npz")
    maps = {m["id"]: m for m in json.loads((LAB4_ROOT / "public-maps.json").read_text())}
    actor = NumpyRecurrentActor(load_weights(wp))
    for mid, pm in [
        ("cramped_room", "self"),
        ("known-bottleneck", "self"),
        ("known-multiroom", "self"),
        ("known-multiroom", "greedy"),
        ("counter_circuit", "self"),
        ("known-handoff", "self"),
    ]:
        trace_map(maps[mid], actor, pm)
