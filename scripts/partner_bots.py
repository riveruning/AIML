"""Diverse training partners for FCP & cross-play generalization (never used at inference)."""
import numpy as np
import kitchen_core as kc
from policy_lib import greedy


class GreedyBot:
    def __init__(self, style="balanced", extra_idle=0.0):
        self.style = style
        self.extra_idle = extra_idle

    def reset(self, seed, role):
        self.role = role
        self.rng = np.random.default_rng(int(seed))

    def act(self, obs):
        if self.extra_idle > 0 and self.rng.random() < self.extra_idle:
            return 4
        return greedy(obs, self.role, self.rng, self.style)


class SpecialistBot:
    """Onion-focused or Delivery-focused specialist partner to force online role adaptation."""

    def __init__(self, specialty="onion"):
        self.specialty = specialty

    def reset(self, seed, role):
        self.role = role
        self.rng = np.random.default_rng(int(seed))
        self.tracker = kc.EpisodeTracker(role)

    def act(self, obs):
        if self.rng.random() < 0.04:
            return int(self.rng.integers(0, 5))
        f, valid, targets, geo, prev_ot = kc.extract_state_and_targets(obs, self.role, self.tracker)
        inv = int(obs["players"][self.role]["inventory"])
        n_unfilled = f[60] * 2.0
        n_cook = f[61] * 2.0
        n_ready = f[62] * 2.0
        can_P = f[6] > 0.5
        sh_onions = f[84] * 4.0
        sh_plates = f[85] * 4.0

        if inv == 9:
            ma = kc.ACT_DELIVER_SOUP if valid[kc.ACT_DELIVER_SOUP] else (kc.ACT_DROP_HANDOFF_SOUP if valid[kc.ACT_DROP_HANDOFF_SOUP] else kc.ACT_YIELD_WAIT)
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
            elif valid[kc.ACT_DROP_HANDOFF_POT] and f[77] >= 0.25:
                ma = kc.ACT_DROP_HANDOFF_POT
            elif valid[kc.ACT_DROP_CLEAR]:
                ma = kc.ACT_DROP_CLEAR
            else:
                ma = kc.ACT_YIELD_WAIT
        else:
            if self.specialty == "onion":
                if n_unfilled > 0 and (valid[kc.ACT_PICK_ONION_CNT] or valid[kc.ACT_PICK_ONION_PILE]):
                    if can_P:
                        ma = kc.ACT_PICK_ONION_CNT if (valid[kc.ACT_PICK_ONION_CNT] and f[65] <= f[64] + 0.1) else (kc.ACT_PICK_ONION_PILE if valid[kc.ACT_PICK_ONION_PILE] else kc.ACT_PICK_ONION_CNT)
                    else:
                        ma = kc.ACT_PICK_ONION_PILE if (sh_onions < 3 and valid[kc.ACT_PICK_ONION_PILE]) else (kc.ACT_PICK_PLATE_PILE if (sh_plates < 1 and valid[kc.ACT_PICK_PLATE_PILE]) else kc.ACT_YIELD_WAIT)
                elif valid[kc.ACT_PICK_SOUP_CNT]:
                    ma = kc.ACT_PICK_SOUP_CNT
                elif can_P and n_ready > 0 and (valid[kc.ACT_PICK_PLATE_CNT] or valid[kc.ACT_PICK_PLATE_PILE]):
                    ma = kc.ACT_PICK_PLATE_CNT if valid[kc.ACT_PICK_PLATE_CNT] else kc.ACT_PICK_PLATE_PILE
                else:
                    ma = kc.ACT_YIELD_WAIT
            else:  # delivery specialist
                if valid[kc.ACT_PICK_SOUP_CNT]:
                    ma = kc.ACT_PICK_SOUP_CNT
                elif can_P and (n_ready > 0 or n_cook > 0) and (valid[kc.ACT_PICK_PLATE_CNT] or valid[kc.ACT_PICK_PLATE_PILE]):
                    ma = kc.ACT_PICK_PLATE_CNT if (valid[kc.ACT_PICK_PLATE_CNT] and f[67] <= f[66] + 0.1) else (kc.ACT_PICK_PLATE_PILE if valid[kc.ACT_PICK_PLATE_PILE] else kc.ACT_PICK_PLATE_CNT)
                elif not can_P and (n_ready > 0 or n_cook > 0) and sh_plates < 2 and valid[kc.ACT_PICK_PLATE_PILE]:
                    ma = kc.ACT_PICK_PLATE_PILE
                elif n_unfilled > 0 and (valid[kc.ACT_PICK_ONION_CNT] or valid[kc.ACT_PICK_ONION_PILE]):
                    ma = kc.ACT_PICK_ONION_CNT if valid[kc.ACT_PICK_ONION_CNT] else kc.ACT_PICK_ONION_PILE
                else:
                    ma = kc.ACT_YIELD_WAIT
        return kc.execute_macro_action(ma, obs, self.role, targets, geo, prev_ot, self.tracker, self.rng)


class IdleBot:
    """Frozen/idle partner to train clean solo recovery without waiting forever."""

    def reset(self, seed, role):
        self.role = role

    def act(self, obs):
        return 4


class FrozenRLBot:
    """FCP frozen snapshot of an earlier RL actor (optionally with stochastic action noise)."""

    def __init__(self, actor, temperature=0.25, extra_noise=0.0):
        self.actor = actor
        self.temperature = temperature
        self.extra_noise = extra_noise

    def reset(self, seed, role):
        self.role = role
        self.rng = np.random.default_rng(int(seed))
        self.tracker = kc.EpisodeTracker(role)
        self.h = self.actor.init_hidden(1)

    def act(self, obs):
        f, valid, targets, geo, prev_ot = kc.extract_state_and_targets(obs, self.role, self.tracker)
        acts, self.h = self.actor.act_greedy_or_sample(
            f[None, :], valid[None, :], self.h, temperature=self.temperature, rngs=[self.rng]
        )
        if self.extra_noise > 0.0 and self.rng.random() < self.extra_noise:
            return int(self.rng.integers(0, 6))
        return kc.execute_macro_action(acts[0], obs, self.role, targets, geo, prev_ot, self.tracker, self.rng)
