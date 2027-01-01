"""LAB4 batched MAPPO inference with verified public routes and bounded search."""
import json
import os
from pathlib import Path
import sys

# The grader allocates a single CPU. Set these before the first NumPy import.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import kitchen_core as kc
from nn_policy import NumpyRecurrentActor
import rl_rollout_planner as rp
import route_policy


class Agent:
    def __init__(self, artifact_dir):
        self.root = Path(artifact_dir)
        self.routes = route_policy.load(self.root)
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
                    shared_chunk_cache=self._chunk_cache, routes=self.routes,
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
            alternate = self.cfg.get('self_portfolio', [])
            specialist = alternate[1] if len(alternate) > 1 else None
            if specialist:
                need_keys.setdefault(specialist, [])

            for j, i in enumerate(active_idx):
                ctrl = self.controllers[i]
                # A kitchen's fixed geometry lasts until reset, even if items move.
                f, v, tg, geo, pot = kc.extract_state_and_targets(
                    observations[i], self.role, self.trackers[i], geo=ctrl.geo, is_cross=not ctrl.is_self_mode)
                if ctrl.geo is None:
                    # Separate narrow corridors favor a checkpoint trained
                    # for coordinated handoffs, without an extra actor call.
                    ctrl.ensemble = self.cross_ens_keys
                    if (specialist and specialist not in self.cross_ens_keys
                            and len(self.cross_ens_keys) == 3
                            and geo.num_comps > 1 and max(geo.degree_py) <= 2):
                        ctrl.ensemble = self.cross_ens_keys[:2] + [specialist]
                ctrl.geo = geo
                obs_arr[j] = f
                val_arr[j] = v
                meta.append((tg, geo, pot))
                if ctrl.is_self_mode:
                    need_keys[self.self_key].append((j, i))
                    if ctrl.step_count <= 40:
                        for ek in ctrl.ensemble:
                            if ek != self.self_key:
                                need_keys[ek].append((j, i))
                        if self.cross_key not in ctrl.ensemble and self.cross_key != self.self_key:
                            need_keys[self.cross_key].append((j, i))
                else:
                    # During a verified greedy response only the cross actor supplies the prior.
                    searching = (self.use_rollout and self.cross_rollout and geo.num_comps == 1
                                 and ctrl.step_count >= 40 and ctrl._infer_partner_mode(self.trackers[i]) == "greedy")
                    if not searching and len(self.cross_ens_keys) > 1:
                        ens_active_rows.append((j, i))
                        for ek in ctrl.ensemble:
                            need_keys[ek].append((j, i))
                        if self.cross_key not in ctrl.ensemble:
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

            # All actors have the same mask. For argmax the log-softmax
            # normalizers are action-independent, so sum the masked logits.
            lg_ens_map = {}
            if ens_active_rows:
                indices = [i for _, i in ens_active_rows]
                ensemble = np.sum([[lg_by_key[self.controllers[i].ensemble[j]][i] for i in indices]
                                   for j in range(len(self.cross_ens_keys))],
                                  axis=0, dtype=np.float64)
                lg_ens_map = dict(zip(indices, ensemble))

            batch_routes = {}
            for j, i in enumerate(active_idx):
                tg, geo, pot = meta[j]
                lgs_i = lg_by_key[self.self_key].get(i)
                lgc_i = lg_by_key[self.cross_key].get(i)
                if lgc_i is None:
                    # The self-play partner check has ended. No single-row GRU call.
                    lgc_i = lgs_i
                if lgs_i is None:
                    lgs_i = lgc_i
                a = self.controllers[i].choose_action(
                    observations[i], geo, self.trackers[i], tg, pot,
                    self.actor_self, self.actor_cross,
                    lgs_i, self.h_by_key[self.self_key][i],
                    lgc_i, self.h_by_key[self.cross_key][i],
                    val_arr[j], obs_arr[j], self.rngs[i],
                    lg_cross_ens=lg_ens_map.get(i), batch_routes=batch_routes,
                )
                ctrl = self.controllers[i]
                if not ctrl.is_self_mode:
                    a = ctrl.resolve_standoff(observations[i], geo, self.trackers[i], int(a))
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
