"""Pure-NumPy parallel rollout worker (zero JAX import inside worker processes!)."""
import sys
from pathlib import Path
import numpy as np

LAB4_ROOT = Path(__file__).resolve().parents[1]
if str(LAB4_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(LAB4_ROOT / "src"))
if str(LAB4_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from fast_env import FastOvercookedEnv
import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
from partner_bots import GreedyBot, SpecialistBot, FrozenRLBot, IdleBot

OBS_DIM = kc.OBS_DIM
CRITIC_DIM = OBS_DIM * 2 + 8
NUM_ACTIONS = kc.NUM_MACRO_ACTIONS

PARTNER_TYPES = {
    "self": 0,
    "greedy_balanced": 1,
    "greedy_delivery": 2,
    "greedy_patient": 3,
    "fcp": 4,
    "fcp_noisy": 4,
    "spec_onion": 5,
    "spec_delivery": 6,
    "greedy_laggy": 7,
    "idle": 7,
}


def worker_rollout(task_args):
    """Run assigned 400-step episodes in one pure-NumPy worker process."""
    (actor_w, fcp_pool_ws, map_specs, partner_modes, ep_seeds, shaping_coef, temp) = task_args
    actor = NumpyRecurrentActor(actor_w)
    fcp_actors = [NumpyRecurrentActor(w) for w in fcp_pool_ws]

    trajs = []
    raw_soups_list = []
    shaped_ret_list = []

    for spec, pmode, seed in zip(map_specs, partner_modes, ep_seeds):
        rng = np.random.default_rng(int(seed))
        env = FastOvercookedEnv(spec)
        swap = bool(rng.random() < 0.5)
        obs = env.reset(rng, random_spawn=(spec["source"] == "generated"), swap_starts=swap)

        if pmode == "self":
            learning_roles = [0, 1]
            partner_bot = None
            ptype_id = PARTNER_TYPES["self"]
        else:
            lrole = int(rng.integers(0, 2))
            prole = 1 - lrole
            learning_roles = [lrole]
            ptype_id = PARTNER_TYPES[pmode]
            if pmode == "greedy_balanced":
                partner_bot = GreedyBot("balanced")
            elif pmode == "greedy_delivery":
                partner_bot = GreedyBot("delivery")
            elif pmode == "greedy_patient":
                partner_bot = GreedyBot("patient")
            elif pmode == "greedy_laggy":
                partner_bot = GreedyBot("balanced", extra_idle=0.35)
            elif pmode == "idle":
                partner_bot = IdleBot()
            elif pmode == "spec_onion":
                partner_bot = SpecialistBot("onion")
            elif pmode == "spec_delivery":
                partner_bot = SpecialistBot("delivery")
            elif pmode == "fcp" and len(fcp_actors) > 0:
                fa = fcp_actors[int(rng.integers(0, len(fcp_actors)))]
                partner_bot = FrozenRLBot(fa, temperature=0.25)
            elif pmode == "fcp_noisy" and len(fcp_actors) > 0:
                fa = fcp_actors[int(rng.integers(0, len(fcp_actors)))]
                partner_bot = FrozenRLBot(fa, temperature=0.80, extra_noise=0.18)
            else:
                partner_bot = GreedyBot("balanced")
                ptype_id = PARTNER_TYPES["greedy_balanced"]
            partner_bot.reset(int(seed) + 7777, prole)

        trackers = [kc.EpisodeTracker(0), kc.EpisodeTracker(1)]
        h_actors = [actor.init_hidden(1), actor.init_hidden(1)]
        p_onehot = np.zeros(8, dtype=np.float32)
        p_onehot[ptype_id] = 1.0

        buf = {}
        for lr in learning_roles:
            buf[lr] = {
                "obs": np.empty((400, OBS_DIM), dtype=np.float32),
                "cobs": np.empty((400, CRITIC_DIM), dtype=np.float32),
                "valid": np.empty((400, NUM_ACTIONS), dtype=np.bool_),
                "act": np.empty((400,), dtype=np.int32),
                "logp": np.empty((400,), dtype=np.float32),
                "rew": np.empty((400,), dtype=np.float32),
            }

        ep_soups = 0.0
        ep_shaped = 0.0

        for t in range(400):
            f0, v0, tg0, geo, pot0 = kc.extract_state_and_targets(obs, 0, trackers[0])
            f1, v1, tg1, _, pot1 = kc.extract_state_and_targets(obs, 1, trackers[1])
            feats = (f0, f1)
            valids = (v0, v1)
            targs = (tg0, tg1)
            pots_prev = (pot0, pot1)

            prev_sh_items = (f0[84] + f0[85]) * 4.0
            prev_invs = (int(obs["players"][0]["inventory"]), int(obs["players"][1]["inventory"]))

            prim_acts = [4, 4]
            chosen_macro = [15, 15]

            for r_id in (0, 1):
                if r_id in learning_roles:
                    logits, h_actors[r_id] = actor.step(feats[r_id][None, :], valids[r_id][None, :], h_actors[r_id])
                    lg = (logits[0] / temp).astype(np.float64)
                    lg = lg - np.max(lg)
                    probs = np.exp(lg)
                    probs = np.where(valids[r_id], probs, 0.0)
                    ps = probs.sum()
                    if ps <= 0:
                        probs = valids[r_id].astype(np.float64)
                        probs /= probs.sum()
                    else:
                        probs = probs / ps
                        probs = probs / probs.sum()
                    ma = int(rng.choice(NUM_ACTIONS, p=probs))
                    logp = float(np.log(max(probs[ma], 1e-12)))
                    chosen_macro[r_id] = ma
                    prim_acts[r_id] = kc.execute_macro_action(
                        ma, obs, r_id, targs[r_id], geo, pots_prev[r_id], trackers[r_id], rng
                    )
                    b = buf[r_id]
                    b["obs"][t] = feats[r_id]
                    b["cobs"][t, :OBS_DIM] = feats[r_id]
                    b["cobs"][t, OBS_DIM:2 * OBS_DIM] = feats[1 - r_id]
                    b["cobs"][t, 2 * OBS_DIM:] = p_onehot
                    b["valid"][t] = valids[r_id]
                    b["act"][t] = ma
                    b["logp"][t] = logp
                else:
                    prim_acts[r_id] = partner_bot.act(obs)

            next_obs, soup_r, _, info = env.step(prim_acts[0], prim_acts[1])
            ep_soups += soup_r

            # Anti-camping shaping (annealed strictly to 0.0 after 40% of training):
            # Strip fast_env's premature dish-pickup +3.0 trap (which fires even when a pot only has 1 onion!),
            # and reward ONLY timely plate pickup (when pot is actually nearly ready upon arrival!).
            raw_sh = [float(info["shaped"][0]), float(info["shaped"][1])]
            extra = [0.0, 0.0]
            if shaping_coef > 0.0:
                new_invs = (int(next_obs["players"][0]["inventory"]), int(next_obs["players"][1]["inventory"]))
                for r_id in (0, 1):
                    # Remove fast_env's premature dish pickup bonus
                    if prev_invs[r_id] == 1 and new_invs[r_id] == 5 and raw_sh[r_id] >= 2.5:
                        raw_sh[r_id] -= 3.0
                team_shaped = raw_sh[0] + raw_sh[1]
                for r_id in learning_roles:
                    ma_r = chosen_macro[r_id]
                    fr = feats[r_id]
                    # 1. Timely plate pickup ONLY: wait_slack_A = fr[104] = (timer - eta)/15 <= 0.30 (~4.5 steps)
                    #    OR disconnected supplier passing plate while a pot is active and shared_plates < 2
                    if prev_invs[r_id] == 1 and new_invs[r_id] == 5:
                        same_c = fr[8] > 0.5
                        can_p = fr[6] > 0.5
                        n_act = fr[61] * 2.0 + fr[62] * 2.0
                        sh_pl = fr[85] * 4.0
                        if can_p and (fr[104] <= 0.30 or fr[106] <= 0.30):
                            extra[r_id] += 2.0
                        elif (not same_c) and (not can_p) and n_act > 0 and sh_pl < 2.0:
                            extra[r_id] += 1.5
                    # 2. Bridge / shared counter handoff discovery (extra bonus for plate bridging!)
                    if ma_r == kc.ACT_DROP_HANDOFF_PLATE and prev_invs[r_id] == 5 and new_invs[r_id] == 1 and prev_sh_items < 3.0:
                        extra[r_id] += 2.2
                    elif ma_r in (kc.ACT_DROP_HANDOFF_POT, kc.ACT_DROP_HANDOFF_SOUP):
                        if prev_invs[r_id] in (3, 9) and new_invs[r_id] == 1 and prev_sh_items < 3.0:
                            extra[r_id] += 1.5
                    elif ma_r in (kc.ACT_PICK_ONION_CNT, kc.ACT_PICK_PLATE_CNT):
                        if prev_invs[r_id] == 1 and new_invs[r_id] in (3, 5):
                            tgt_c = targs[r_id].get(ma_r, (None, False))[0]
                            if tgt_c in geo.shared_counters or tgt_c in geo.bridge_counters:
                                extra[r_id] += 0.6
                    elif ma_r == kc.ACT_PICK_SOUP_CNT and prev_invs[r_id] == 1 and new_invs[r_id] == 9:
                        extra[r_id] += 2.0
                    # 3. Onion pre-staging cache when all pots are cooking
                    elif ma_r == kc.ACT_DROP_CLEAR and prev_invs[r_id] == 3 and new_invs[r_id] == 1:
                        n_unf = fr[60] * 2.0
                        n_act = fr[61] * 2.0 + fr[62] * 2.0
                        cnt_o = fr[80] * 4.0
                        if n_unf == 0 and n_act > 0 and cnt_o < 2.0:
                            extra[r_id] += 1.0
                    # 4. Ready-pot stall penalty (directly attacks ReadyW=46 wasted steps!)
                    pt_next = next_obs["pot_timers"]
                    n_ready_idle = sum(1 for px, py in geo.pots if int(pt_next[py, px]) == 0)
                    if n_ready_idle > 0:
                        extra[r_id] -= 0.25 * n_ready_idle
            else:
                team_shaped = 0.0

            for r_id in learning_roles:
                r_tot = 20.0 * soup_r + shaping_coef * (0.5 * team_shaped + extra[r_id])
                buf[r_id]["rew"][t] = r_tot
                ep_shaped += r_tot / len(learning_roles)

            obs = next_obs

        raw_soups_list.append(ep_soups)
        shaped_ret_list.append(ep_shaped)
        for lr in learning_roles:
            trajs.append(buf[lr])

    return trajs, raw_soups_list, shaped_ret_list
