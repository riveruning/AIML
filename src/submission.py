"""LAB4 Multi-Agent Cooperative RL Submission.

Loads frozen Dual-Specialist Recurrent GRU Actors (trained via CTDE MAPPO + FCP + Procedural Maps)
from artifact_dir, maintains strictly independent per-episode recurrent & partner state, identifies
partner type online strictly from public observations, and runs:
  - Mode A (Self-Play): Zero-communication Chunked Logit-Biased RL-Guided Beam Search across our
    4-actor RL portfolio with zero live NN overhead during verified chunk execution.
  - Mode B (Unseen RL / Teacher PPO / Laggy / Role-Biased / Slow Partners):
    3-Actor Log-Prob Ensemble (v3_full + v4_cross + v6_robust_cross) + Handoff Anti-Deadlock Guard.
  - Mode C (Greedy-like Partners):
    Full-Strength Closed-Loop Logit-Biased + Action-Branch RL-MPC Rollout Best-Response.
"""
import json
from pathlib import Path
import sys
import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
import rl_rollout_planner as rp


class Agent:
    def __init__(self, artifact_dir):
        self.root = Path(artifact_dir)
        cfg_path = self.root / "config.json"
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.temperature = float(self.cfg.get("temperature", 0.0))
        self.use_rollout = bool(self.cfg.get("use_rollout", False))
        self.rollout_horizon = int(self.cfg.get("rollout_horizon", 30))
        self.rl_rollout_horizon = int(self.cfg.get("rl_rollout_horizon", 18))
        self.rollout_prior = float(self.cfg.get("rollout_prior", 0.25))
        self.self_rollout = bool(self.cfg.get("self_rollout", True))
        self.cross_rollout = bool(self.cfg.get("cross_rollout", True))
        self.rl_cross_rollout = bool(self.cfg.get("rl_cross_rollout", False))
        self.self_chunk_len = int(self.cfg.get("self_chunk_len", 42))
        self.self_lookahead = int(self.cfg.get("self_lookahead", 72))
        self.self_samples = int(self.cfg.get("self_samples", 18))

        # Deduplicate loaded actors by filename so shared weights aren't loaded or stepped twice
        loaded = {}
        self._actor_names = []

        def _load(fname):
            if fname not in loaded:
                loaded[fname] = NumpyRecurrentActor(self.root / fname)
                self._actor_names.append(fname)
            return loaded[fname]

        self._loaded = loaded
        if "self_weights" in self.cfg and "cross_weights" in self.cfg:
            self.dual_mode = True
            self.self_key = self.cfg["self_weights"]
            self.cross_key = self.cfg["cross_weights"]
            self.actor_self = _load(self.self_key)
            self.actor_cross = _load(self.cross_key)
            port_files = self.cfg.get("self_portfolio", [self.self_key, self.cross_key])
            self.actors_self = [_load(f) for f in port_files]
            ens_files = self.cfg.get("cross_ensemble", [self.cross_key])
            self.cross_ens_keys = list(dict.fromkeys(ens_files))
            for f in self.cross_ens_keys:
                _load(f)
            self.actors = [self.actor_self, self.actor_cross]
        else:
            self.dual_mode = False
            weight_files = self.cfg.get("weights", ["model_weights.npz"])
            if isinstance(weight_files, str):
                weight_files = [weight_files]
            self.actors = [_load(wf) for wf in weight_files]
            self.self_key = weight_files[0]
            self.cross_key = weight_files[0]
            self.actor_self = self.actors[0]
            self.actor_cross = self.actors[0]
            self.actors_self = list(self.actors)
            self.cross_ens_keys = [self.cross_key]

        self.role = 0
        self.rngs = []
        self.trackers = []
        self.hiddens = []
        self.h_by_key = {}
        self.controllers = []
        self._chunk_cache = {}

    def reset(self, episode_seeds, role):
        self.role = int(role)
        n = len(episode_seeds)
        self.rngs = [np.random.default_rng(int(s)) for s in episode_seeds]
        self.trackers = [kc.EpisodeTracker(self.role) for _ in range(n)]
        self.hiddens = [actor.init_hidden(n) for actor in self.actors]
        self.h_by_key = {k: act.init_hidden(n) for k, act in self._loaded.items()}
        self._chunk_cache = {}
        if self.dual_mode or self.use_rollout:
            self.controllers = [
                rp.DualEpisodeController(
                    self.role, self.actor_self, self.actor_cross,
                    actors_self=self.actors_self,
                    use_rollout=self.use_rollout,
                    horizon=self.rollout_horizon,
                    rl_horizon=self.rl_rollout_horizon,
                    prior_weight=self.rollout_prior,
                    self_rollout=self.self_rollout,
                    cross_rollout=self.cross_rollout,
                    rl_cross_rollout=self.rl_cross_rollout,
                    self_chunk_len=self.self_chunk_len,
                    self_lookahead=self.self_lookahead,
                    self_samples=self.self_samples,
                    shared_chunk_cache=self._chunk_cache,
                )
                for _ in range(n)
            ]
        else:
            self.controllers = []

    def act_batch(self, observations):
        B = len(observations)
        if B == 0:
            return []

        if self.dual_mode or self.use_rollout:
            actions = [None] * B
            active_idx = []
            # Fast zero-NN path for episodes currently executing a verified self-play chunk!
            for i in range(B):
                a_fast = self.controllers[i].try_fast_chunk_step(observations[i], self.trackers[i])
                if a_fast is not None:
                    actions[i] = a_fast if 0 <= a_fast < 6 else 4
                else:
                    active_idx.append(i)

            if not active_idx:
                return actions

            M = len(active_idx)
            obs_arr = np.empty((M, kc.OBS_DIM), dtype=np.float32)
            val_arr = np.empty((M, kc.NUM_MACRO_ACTIONS), dtype=np.bool_)
            meta = []
            need_keys = {k: [] for k in set([self.self_key, self.cross_key] + self.cross_ens_keys)}
            ens_active_rows = []

            for j, i in enumerate(active_idx):
                ctrl = self.controllers[i]
                f, v, tg, geo, pot = kc.extract_state_and_targets(observations[i], self.role, self.trackers[i], is_cross=(not ctrl.is_self_mode))
                obs_arr[j] = f
                val_arr[j] = v
                meta.append((tg, geo, pot))
                if ctrl.is_self_mode:
                    need_keys[self.self_key].append((j, i))
                    if ctrl.step_count < 40:
                        for ek in self.cross_ens_keys:
                            if ek != self.self_key:
                                need_keys[ek].append((j, i))
                        if self.cross_key not in self.cross_ens_keys and self.cross_key != self.self_key:
                            need_keys[self.cross_key].append((j, i))
                else:
                    # Cross-play: always step cross_key; step full ensemble whenever not confirmed fast greedy!
                    p_mode_est = ctrl._infer_partner_mode(self.trackers[i])
                    use_ens = (p_mode_est != "greedy") or (ctrl.step_count < 40)
                    if use_ens and len(self.cross_ens_keys) > 1:
                        ens_active_rows.append((j, i))
                        for ek in self.cross_ens_keys:
                            need_keys[ek].append((j, i))
                        if self.cross_key not in self.cross_ens_keys:
                            need_keys[self.cross_key].append((j, i))
                    else:
                        need_keys[self.cross_key].append((j, i))

            # Single deduplicated batched forward pass per required actor!
            lg_by_key = {k: {} for k in need_keys}
            for k, pairs in need_keys.items():
                if not pairs:
                    continue
                rj = [x[0] for x in pairs]
                ri = [x[1] for x in pairs]
                lgs, nhs = self._loaded[k].step(obs_arr[rj], val_arr[rj], self.h_by_key[k][ri])
                for idx_r, i in enumerate(ri):
                    self.h_by_key[k][i] = nhs[idx_r]
                    lg_by_key[k][i] = lgs[idx_r]

            # Combine log-probabilities for Mode B ensemble episodes
            lg_ens_map = {}
            if ens_active_rows and len(self.cross_ens_keys) > 1:
                for j, i in ens_active_rows:
                    vv = val_arr[j]
                    lp_sum = np.zeros(kc.NUM_MACRO_ACTIONS, dtype=np.float64)
                    for ek in self.cross_ens_keys:
                        lg64 = lg_by_key[ek][i].astype(np.float64)
                        lg64 = lg64 - np.max(lg64)
                        lse = np.log(np.maximum(np.sum(np.where(vv, np.exp(lg64), 0.0)), 1e-30))
                        lp_sum += (lg64 - lse)
                    lg_ens_map[i] = np.where(vv, (lp_sum / len(self.cross_ens_keys)).astype(np.float32), -1e9)

            for j, i in enumerate(active_idx):
                tg, geo, pot = meta[j]
                lgs_i = lg_by_key[self.self_key].get(i)
                lgc_i = lg_by_key[self.cross_key].get(i)
                if lgc_i is None:
                    lgs_tmp, nh_tmp = self.actor_cross.step(obs_arr[j:j + 1], val_arr[j:j + 1], self.h_by_key[self.cross_key][i:i + 1])
                    self.h_by_key[self.cross_key][i] = nh_tmp[0]
                    lgc_i = lgs_tmp[0]
                if lgs_i is None:
                    lgs_i = lgc_i
                a = self.controllers[i].choose_action(
                    observations[i], geo, self.trackers[i], tg, pot,
                    self.actor_self, self.actor_cross,
                    lgs_i, self.h_by_key[self.self_key][i],
                    lgc_i, self.h_by_key[self.cross_key][i],
                    val_arr[j], obs_arr[j], self.rngs[i],
                    lg_cross_ens=lg_ens_map.get(i),
                )
                actions[i] = int(a) if 0 <= int(a) < 6 else 4
            return actions

        obs_arr = np.empty((B, kc.OBS_DIM), dtype=np.float32)
        val_arr = np.empty((B, kc.NUM_MACRO_ACTIONS), dtype=np.bool_)
        meta = []
        for i in range(B):
            f, v, tg, geo, pot = kc.extract_state_and_targets(observations[i], self.role, self.trackers[i])
            obs_arr[i] = f
            val_arr[i] = v
            meta.append((tg, geo, pot))

        if len(self.actors) == 1:
            logits, self.hiddens[0] = self.actors[0].step(obs_arr, val_arr, self.hiddens[0])
        else:
            log_probs_sum = np.zeros((B, kc.NUM_MACRO_ACTIONS), dtype=np.float64)
            for k, actor in enumerate(self.actors):
                lg, self.hiddens[k] = actor.step(obs_arr, val_arr, self.hiddens[k])
                lg64 = lg.astype(np.float64)
                lg64 = lg64 - lg64.max(axis=-1, keepdims=True)
                lse = np.log(np.maximum(np.sum(np.where(val_arr, np.exp(lg64), 0.0), axis=-1, keepdims=True), 1e-30))
                log_probs_sum += (lg64 - lse)
            logits = np.where(val_arr, (log_probs_sum / len(self.actors)).astype(np.float32), -1e9)

        if self.temperature <= 1e-6:
            macro_acts = np.argmax(logits, axis=-1).astype(int).tolist()
        else:
            scaled = (logits / self.temperature).astype(np.float64)
            scaled = scaled - scaled.max(axis=-1, keepdims=True)
            probs = np.exp(scaled)
            probs = np.where(val_arr, probs, 0.0)
            sums = probs.sum(axis=-1, keepdims=True)
            probs = np.where(sums > 0, probs / np.maximum(sums, 1e-12), val_arr.astype(np.float64) / np.maximum(val_arr.sum(axis=-1, keepdims=True), 1.0))
            probs = probs / probs.sum(axis=-1, keepdims=True)
            macro_acts = [int(r.choice(kc.NUM_MACRO_ACTIONS, p=p)) for r, p in zip(self.rngs, probs)]

        actions = []
        for i in range(B):
            tg, geo, pot = meta[i]
            a = kc.execute_macro_action(macro_acts[i], observations[i], self.role, tg, geo, pot, self.trackers[i], self.rngs[i])
            actions.append(int(a) if 0 <= int(a) < 6 else 4)
        return actions
