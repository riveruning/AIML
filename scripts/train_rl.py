"""Fast Multiprocessing (Pure-NumPy Workers) + Static-Shape JAX/Optax Recurrent CTDE MAPPO trainer.

Supports all 4 ablation modes required by lab4.pdf:
  - baseline : Self-play only on the 10 known maps
  - imp_a    : Diverse Partner Pool + FCP + online partner adaptation (10 known maps)
  - imp_b    : Procedural Map Domain Randomization (known + generated maps, self-play)
  - full     : Both Improvement A + Improvement B (CTDE MAPPO + FCP + Procedural Maps)
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import jax
import jax.numpy as jnp
import numpy as np
import optax

LAB4_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB4_ROOT / "src"))
sys.path.insert(0, str(LAB4_ROOT / "scripts"))

from arena.maps import FAMILIES, generate
from nn_policy import NumpyRecurrentActor
from rollout_worker import worker_rollout, OBS_DIM, CRITIC_DIM, NUM_ACTIONS
from eval_parallel import eval_actor_parallel, load_known_maps


# ---------------- JAX Network Definitions (bit-exact with NumpyRecurrentActor) ----------------

def _layer_norm(x, scale, bias, eps=1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps) * scale + bias


def init_params(seed, hidden_dim=192, critic_dim=256):
    key = jax.random.PRNGKey(seed)
    ks = jax.random.split(key, 16)

    def orth(k, shape, scale=np.sqrt(2.0)):
        a = jax.random.normal(k, shape)
        if shape[0] >= shape[1]:
            q, r = jnp.linalg.qr(a)
            d = jnp.sign(jnp.diag(r))
            q = q * jnp.where(d == 0, 1.0, d)
            return (q * scale).astype(jnp.float32)
        else:
            q, r = jnp.linalg.qr(a.T)
            d = jnp.sign(jnp.diag(r))
            q = q * jnp.where(d == 0, 1.0, d)
            return (q.T * scale).astype(jnp.float32)

    H, C = hidden_dim, critic_dim
    actor = {
        "in_w": orth(ks[0], (OBS_DIM, H), np.sqrt(2.0)),
        "in_b": jnp.zeros((H,), dtype=jnp.float32),
        "in_ln_s": jnp.ones((H,), dtype=jnp.float32),
        "in_ln_b": jnp.zeros((H,), dtype=jnp.float32),
        "res_w": orth(ks[1], (H, H), 0.5),
        "res_b": jnp.zeros((H,), dtype=jnp.float32),
        "res_ln_s": jnp.ones((H,), dtype=jnp.float32),
        "res_ln_b": jnp.zeros((H,), dtype=jnp.float32),
        "gru_wx": orth(ks[2], (H, 3 * H), 1.0),
        "gru_wh": jnp.concatenate([orth(ks[3], (H, H), 1.0), orth(ks[4], (H, H), 1.0), orth(ks[5], (H, H), 1.0)], axis=-1),
        "gru_bg": jnp.zeros((3 * H,), dtype=jnp.float32),
        "gru_bh": jnp.zeros((3 * H,), dtype=jnp.float32),
        "head_w": orth(ks[6], (H, NUM_ACTIONS), 0.01),
        "head_b": jnp.zeros((NUM_ACTIONS,), dtype=jnp.float32),
    }
    critic = {
        "c_in_w": orth(ks[7], (CRITIC_DIM, C), np.sqrt(2.0)),
        "c_in_b": jnp.zeros((C,), dtype=jnp.float32),
        "c_in_ln_s": jnp.ones((C,), dtype=jnp.float32),
        "c_in_ln_b": jnp.zeros((C,), dtype=jnp.float32),
        "c_gru_wx": orth(ks[8], (C, 3 * C), 1.0),
        "c_gru_wh": jnp.concatenate([orth(ks[9], (C, C), 1.0), orth(ks[10], (C, C), 1.0), orth(ks[11], (C, C), 1.0)], axis=-1),
        "c_gru_bg": jnp.zeros((3 * C,), dtype=jnp.float32),
        "c_gru_bh": jnp.zeros((3 * C,), dtype=jnp.float32),
        "c_head_w": orth(ks[12], (C, 1), 1.0),
        "c_head_b": jnp.zeros((1,), dtype=jnp.float32),
    }
    return {"actor": actor, "critic": critic}


def actor_forward_seq(a_params, obs_seq, valid_seq, h0):
    H = h0.shape[-1]
    x = obs_seq @ a_params["in_w"] + a_params["in_b"]
    x = jax.nn.silu(_layer_norm(x, a_params["in_ln_s"], a_params["in_ln_b"]))
    r = x @ a_params["res_w"] + a_params["res_b"]
    x = x + jax.nn.silu(_layer_norm(r, a_params["res_ln_s"], a_params["res_ln_b"]))

    def gru_step(h, xt):
        gx = xt @ a_params["gru_wx"] + a_params["gru_bg"]
        gh = h @ a_params["gru_wh"] + a_params["gru_bh"]
        z = jax.nn.sigmoid(gx[:, :H] + gh[:, :H])
        rg = jax.nn.sigmoid(gx[:, H:2 * H] + gh[:, H:2 * H])
        n = jnp.tanh(gx[:, 2 * H:] + rg * gh[:, 2 * H:])
        nh = (1.0 - z) * n + z * h
        return nh, nh

    final_h, hs = jax.lax.scan(gru_step, h0, x)
    logits = hs @ a_params["head_w"] + a_params["head_b"]
    masked = jnp.where(valid_seq, logits, -1e9)
    return masked, final_h


def critic_forward_seq(c_params, cobs_seq, h0):
    C = h0.shape[-1]
    x = cobs_seq @ c_params["c_in_w"] + c_params["c_in_b"]
    x = jax.nn.silu(_layer_norm(x, c_params["c_in_ln_s"], c_params["c_in_ln_b"]))

    def gru_step(h, xt):
        gx = xt @ c_params["c_gru_wx"] + c_params["c_gru_bg"]
        gh = h @ c_params["c_gru_wh"] + c_params["c_gru_bh"]
        z = jax.nn.sigmoid(gx[:, :C] + gh[:, :C])
        rg = jax.nn.sigmoid(gx[:, C:2 * C] + gh[:, C:2 * C])
        n = jnp.tanh(gx[:, 2 * C:] + rg * gh[:, 2 * C:])
        nh = (1.0 - z) * n + z * h
        return nh, nh

    final_h, hs = jax.lax.scan(gru_step, h0, x)
    vals = (hs @ c_params["c_head_w"] + c_params["c_head_b"])[..., 0]
    return vals, final_h


def export_actor_numpy(params):
    return {k: np.asarray(v, dtype=np.float32) for k, v in params["actor"].items()}


def verify_jax_numpy_equiv(params):
    np_actor = NumpyRecurrentActor(export_actor_numpy(params))
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((5, 4, OBS_DIM)).astype(np.float32)
    valid = np.ones((5, 4, NUM_ACTIONS), dtype=bool)
    valid[:, :, 3] = False
    h0 = np.zeros((4, np_actor.hidden_dim), dtype=np.float32)
    jax_logits, _ = actor_forward_seq(params["actor"], jnp.asarray(obs), jnp.asarray(valid), jnp.asarray(h0))
    jax_logits = np.asarray(jax_logits)
    h = np_actor.init_hidden(4)
    np_logits = []
    for t in range(5):
        lg, h = np_actor.step(obs[t], valid[t], h)
        np_logits.append(lg)
    np_logits = np.stack(np_logits, axis=0)
    max_diff = float(np.max(np.abs(jax_logits[valid] - np_logits[valid])))
    assert max_diff < 1e-4, f"JAX vs NumPy actor mismatch: {max_diff}"
    return max_diff


def _build_train_maps(use_generated, n_gen_per_fam=80):
    known = load_known_maps()
    by_fam = {f: [] for f in FAMILIES}
    for m in known:
        by_fam[m["family"]].append(m)
    gen_by_fam = {f: [] for f in FAMILIES}
    if use_generated:
        # Training seeds strictly disjoint from held-out validation seeds 1001..1402 & stress 5001..5010!
        for fam in FAMILIES:
            for s in range(1, n_gen_per_fam + 1):
                gen_by_fam[fam].append(generate(fam, s, name=f"tr-{fam}-{s}"))
    return by_fam, gen_by_fam


def train(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_partner_pool = args.mode in ("imp_a", "full", "cross_spec", "robust_cross")
    use_gen_maps = args.mode in ("imp_b", "full", "self_spec", "cross_spec", "robust_cross")
    n_gen = 240 if args.mode == "robust_cross" else 80

    known_by_fam, gen_by_fam = _build_train_maps(use_gen_maps, n_gen_per_fam=n_gen)
    params = init_params(args.seed, hidden_dim=args.hidden, critic_dim=args.critic_hidden)

    if args.init_actor:
        with np.load(args.init_actor, allow_pickle=False) as w:
            for k in params["actor"]:
                params["actor"][k] = jnp.asarray(w[k], dtype=jnp.float32)
        print(f"[WarmStart] Loaded initial actor weights from {args.init_actor}", flush=True)

    equiv_err = verify_jax_numpy_equiv(params)
    print(f"[Init] mode={args.mode} seed={args.seed} hidden={args.hidden} | JAX-NumPy max diff={equiv_err:.2e}", flush=True)

    # Fixed static trajectory count N=64 per update -> ZERO JAX re-compilation!
    # baseline/imp_b/self_spec : 32 self-play episodes = 64 learning trajectories
    # imp_a/full               : 16 self-play (32 trajs) + 32 cross-play (32 trajs) = 64 trajs
    # cross_spec               : 0 self-play + 64 cross-play episodes = 64 learning trajectories!
    if args.mode in ("cross_spec", "robust_cross"):
        n_self_eps, n_cross_eps = 0, 64
    elif use_partner_pool:
        n_self_eps, n_cross_eps = 16, 32
    else:
        n_self_eps, n_cross_eps = 32, 0
    eps_per_update = n_self_eps + n_cross_eps
    N_STATIC = 64
    chunk_len = 50
    n_chunks = 400 // chunk_len  # 8
    total_seqs = N_STATIC * n_chunks  # 512
    mb_size = total_seqs // args.minibatches  # 128

    total_grad_steps = args.updates * args.ppo_epochs * args.minibatches
    lr_sched = optax.cosine_decay_schedule(args.lr, total_grad_steps, alpha=0.06)
    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr_sched, eps=1e-5))
    opt_state = optimizer.init(params)

    gamma = float(args.gamma)
    gae_lambda = 0.95

    @jax.jit
    def compute_values_and_hiddens(params, obs_full, cobs_full):
        H = args.hidden
        C = args.critic_hidden
        a_p = params["actor"]
        c_p = params["critic"]

        x = obs_full @ a_p["in_w"] + a_p["in_b"]
        x = jax.nn.silu(_layer_norm(x, a_p["in_ln_s"], a_p["in_ln_b"]))
        r = x @ a_p["res_w"] + a_p["res_b"]
        x = x + jax.nn.silu(_layer_norm(r, a_p["res_ln_s"], a_p["res_ln_b"]))

        def a_step(h, xt):
            gx = xt @ a_p["gru_wx"] + a_p["gru_bg"]
            gh = h @ a_p["gru_wh"] + a_p["gru_bh"]
            z = jax.nn.sigmoid(gx[:, :H] + gh[:, :H])
            rg = jax.nn.sigmoid(gx[:, H:2 * H] + gh[:, H:2 * H])
            n = jnp.tanh(gx[:, 2 * H:] + rg * gh[:, 2 * H:])
            nh = (1.0 - z) * n + z * h
            return nh, h

        _, ah_all = jax.lax.scan(a_step, jnp.zeros((N_STATIC, H), dtype=jnp.float32), x)

        cx = cobs_full @ c_p["c_in_w"] + c_p["c_in_b"]
        cx = jax.nn.silu(_layer_norm(cx, c_p["c_in_ln_s"], c_p["c_in_ln_b"]))

        def c_step(h, xt):
            gx = xt @ c_p["c_gru_wx"] + c_p["c_gru_bg"]
            gh = h @ c_p["c_gru_wh"] + c_p["c_gru_bh"]
            z = jax.nn.sigmoid(gx[:, :C] + gh[:, :C])
            rg = jax.nn.sigmoid(gx[:, C:2 * C] + gh[:, C:2 * C])
            n = jnp.tanh(gx[:, 2 * C:] + rg * gh[:, 2 * C:])
            nh = (1.0 - z) * n + z * h
            return nh, (h, nh)

        _, (ch_pre, ch_post) = jax.lax.scan(c_step, jnp.zeros((N_STATIC, C), dtype=jnp.float32), cx)
        vals = (ch_post @ c_p["c_head_w"] + c_p["c_head_b"])[..., 0]
        starts = jnp.arange(0, 400, chunk_len)
        return vals, ah_all[starts], ch_pre[starts]

    @jax.jit
    def ppo_minibatch_step(params, opt_state, obs_mb, cobs_mb, val_mb, act_mb, old_lp_mb, adv_mb, ret_mb, ah0_mb, ch0_mb, ent_coef):
        def loss_fn(p):
            logits, _ = actor_forward_seq(p["actor"], obs_mb, val_mb, ah0_mb)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            probs = jnp.exp(log_probs)
            new_lp = jnp.take_along_axis(log_probs, act_mb[..., None], axis=-1)[..., 0]
            ratio = jnp.exp(new_lp - old_lp_mb)
            pg1 = -adv_mb * ratio
            pg2 = -adv_mb * jnp.clip(ratio, 1.0 - 0.2, 1.0 + 0.2)
            pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
            ent = -jnp.sum(jnp.where(val_mb, probs * log_probs, 0.0), axis=-1)
            ent_loss = jnp.mean(ent)
            values, _ = critic_forward_seq(p["critic"], cobs_mb, ch0_mb)
            v_loss = 0.5 * jnp.mean((values - ret_mb) ** 2)
            return pg_loss + 0.5 * v_loss - ent_coef * ent_loss, (pg_loss, v_loss, ent_loss)

        (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, new_os = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), new_os, aux

    rng = np.random.default_rng(args.seed + 999)
    fcp_pool = [export_actor_numpy(params)]
    if args.fcp_dir:
        for pth in sorted(Path(args.fcp_dir).glob("*.npz")):
            with np.load(pth, allow_pickle=False) as w:
                fcp_pool.append({k: np.asarray(w[k], dtype=np.float32) for k in w.files})
        print(f"[FCP] Preloaded {len(fcp_pool)} FCP snapshots", flush=True)

    if args.mode == "robust_cross":
        cross_choices = ["greedy_balanced", "greedy_delivery", "greedy_patient", "fcp", "fcp_noisy", "greedy_laggy", "spec_onion", "spec_delivery", "idle"]
        cross_probs = [0.20, 0.16, 0.16, 0.16, 0.12, 0.08, 0.05, 0.05, 0.02]
    elif args.mode == "cross_spec":
        cross_choices = ["greedy_balanced", "greedy_delivery", "greedy_patient", "fcp", "spec_onion", "spec_delivery", "greedy_laggy"]
        cross_probs = [0.24, 0.19, 0.19, 0.18, 0.08, 0.08, 0.04]
    else:
        cross_choices = ["greedy_balanced", "greedy_delivery", "greedy_patient", "fcp", "spec_onion", "spec_delivery", "greedy_laggy"]
        cross_probs = [0.22, 0.16, 0.16, 0.22, 0.08, 0.08, 0.08]

    best_B = -1.0
    total_env_steps = 0
    t_start = time.perf_counter()
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    n_workers = min(args.workers, os.cpu_count() or 4)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        for upd in range(1, args.updates + 1):
            frac = (upd - 1) / max(args.updates - 1, 1)
            shaping_coef = max(0.0, 1.0 - frac / 0.40) * args.shaping_scale
            ent_coef = args.ent_start * (1.0 - frac) + args.ent_end * frac

            actor_w = export_actor_numpy(params)

            # Build exact n_self_eps + n_cross_eps episode specs balanced across 5 families!
            ep_maps, ep_partners, ep_seeds = [], [], []
            p_list = ["self"] * n_self_eps + list(rng.choice(cross_choices, size=n_cross_eps, p=cross_probs))
            rng.shuffle(p_list)

            fam_probs = [0.14, 0.24, 0.18, 0.22, 0.22]
            gen_prob = 0.65 if args.mode == "robust_cross" else 0.55
            for e, pm in enumerate(p_list):
                if args.mode == "robust_cross":
                    fam = str(rng.choice(FAMILIES, p=fam_probs))
                else:
                    fam = FAMILIES[(e + upd) % len(FAMILIES)]
                if use_gen_maps and rng.random() < gen_prob:
                    glist = gen_by_fam[fam]
                    spec = glist[int(rng.integers(0, len(glist)))]
                else:
                    klist = known_by_fam[fam]
                    spec = klist[int(rng.integers(0, len(klist)))]
                ep_maps.append(spec)
                ep_partners.append(str(pm))
                ep_seeds.append(int(rng.integers(0, 2**31 - 1)))

            fcp_subset = fcp_pool[-8:]
            tasks = []
            for w_i in range(n_workers):
                sl = slice(w_i, eps_per_update, n_workers)
                if len(ep_maps[sl]) > 0:
                    tasks.append((actor_w, fcp_subset, ep_maps[sl], ep_partners[sl], ep_seeds[sl], shaping_coef, 1.0))

            t_roll = time.perf_counter()
            results = pool.map(worker_rollout, tasks)
            dt_roll = time.perf_counter() - t_roll

            trajs, soups_all, shaped_all = [], [], []
            for trs, sp, sh in results:
                trajs.extend(trs)
                soups_all.extend(sp)
                shaped_all.extend(sh)

            assert len(trajs) == N_STATIC, f"Expected {N_STATIC} trajs, got {len(trajs)}"
            total_env_steps += eps_per_update * 400

            obs_full = np.stack([tr["obs"] for tr in trajs], axis=1)
            cobs_full = np.stack([tr["cobs"] for tr in trajs], axis=1)
            valid_full = np.stack([tr["valid"] for tr in trajs], axis=1)
            act_full = np.stack([tr["act"] for tr in trajs], axis=1)
            logp_full = np.stack([tr["logp"] for tr in trajs], axis=1)
            rew_full = np.stack([tr["rew"] for tr in trajs], axis=1)

            t_upd = time.perf_counter()
            vals_j, ah0_j, ch0_j = compute_values_and_hiddens(params, jnp.asarray(obs_full), jnp.asarray(cobs_full))
            vals_full = np.asarray(vals_j)
            ah0_chunks = np.asarray(ah0_j).reshape(-1, args.hidden)
            ch0_chunks = np.asarray(ch0_j).reshape(-1, args.critic_hidden)

            adv_full = np.zeros_like(rew_full)
            gae = np.zeros(N_STATIC, dtype=np.float32)
            for t in range(399, -1, -1):
                next_v = vals_full[t + 1] if t < 399 else 0.0
                delta = rew_full[t] + gamma * next_v - vals_full[t]
                gae = delta + gamma * gae_lambda * gae
                adv_full[t] = gae
            ret_full = adv_full + vals_full
            adv_full = (adv_full - adv_full.mean()) / (adv_full.std() + 1e-8)

            def to_chunks(arr):
                sh = arr.shape
                arr = arr.reshape(n_chunks, chunk_len, N_STATIC, *sh[2:])
                arr = np.swapaxes(arr, 0, 1)
                return arr.reshape(chunk_len, total_seqs, *sh[2:])

            obs_c = to_chunks(obs_full)
            cobs_c = to_chunks(cobs_full)
            val_c = to_chunks(valid_full)
            act_c = to_chunks(act_full)
            lp_c = to_chunks(logp_full)
            adv_c = to_chunks(adv_full)
            ret_c = to_chunks(ret_full)

            pg_ls, v_ls, ent_ls = [], [], []
            for _ in range(args.ppo_epochs):
                perm = rng.permutation(total_seqs)
                for mb in range(args.minibatches):
                    idx = perm[mb * mb_size:(mb + 1) * mb_size]
                    params, opt_state, (pgl, vl, entl) = ppo_minibatch_step(
                        params, opt_state,
                        jnp.asarray(obs_c[:, idx]),
                        jnp.asarray(cobs_c[:, idx]),
                        jnp.asarray(val_c[:, idx]),
                        jnp.asarray(act_c[:, idx]),
                        jnp.asarray(lp_c[:, idx]),
                        jnp.asarray(adv_c[:, idx]),
                        jnp.asarray(ret_c[:, idx]),
                        jnp.asarray(ah0_chunks[idx]),
                        jnp.asarray(ch0_chunks[idx]),
                        jnp.float32(ent_coef),
                    )
                    pg_ls.append(float(pgl)); v_ls.append(float(vl)); ent_ls.append(float(entl))
            dt_upd = time.perf_counter() - t_upd

            if upd in (15, 35, 60, 90, 130, 170, 210, 260, 300):
                snap = export_actor_numpy(params)
                fcp_pool.append(snap)
                np.savez(out_dir / f"fcp_u{upd}.npz", **snap)

            rec = dict(
                update=upd,
                joint_env_steps=total_env_steps,
                wall_seconds=round(time.perf_counter() - t_start, 2),
                shaping_coef=round(shaping_coef, 3),
                train_raw_soups=round(float(np.mean(soups_all)), 3),
                train_shaped_ret=round(float(np.mean(shaped_all)), 2),
                pg_loss=round(float(np.mean(pg_ls)), 4),
                v_loss=round(float(np.mean(v_ls)), 2),
                entropy=round(float(np.mean(ent_ls)), 4),
                dt_roll=round(dt_roll, 2),
                dt_upd=round(dt_upd, 2),
            )

            if upd % args.eval_every == 0 or upd == args.updates:
                w_cur = export_actor_numpy(params)
                ev = eval_actor_parallel(w_cur, episodes=args.eval_episodes, pool=pool, label=f"{args.mode}_u{upd}")
                rec["eval_B"] = round(ev["B"], 4)
                rec["eval_self"] = round(ev["self"], 4)
                rec["eval_cross"] = round(ev["cross"], 4)
                rec["eval_transfer"] = round(ev["transfer"], 4)
                # Track specialist target metric for self_spec / cross_spec, or overall B otherwise!
                if args.mode == "self_spec":
                    score_metric = 0.65 * ev["self"] + 0.35 * ev["transfer"]
                elif args.mode in ("cross_spec", "robust_cross"):
                    score_metric = 0.55 * ev["cross"] + 0.45 * ev["transfer"]
                else:
                    score_metric = ev["B"]
                if score_metric > best_B:
                    best_B = score_metric
                    np.savez(out_dir / "best_weights.npz", **w_cur)
                    print(f"  >>> NEW BEST {args.mode} (seed {args.seed}): metric={best_B:.3f} (B={ev['B']:.3f} self={ev['self']:.3f} cross={ev['cross']:.3f} trans={ev['transfer']:.3f})", flush=True)
                np.savez(out_dir / "latest_weights.npz", **w_cur)
                if upd in (120, 160, 200, 240, 280, 320, 360):
                    np.savez(out_dir / f"ckpt_u{upd}.npz", **w_cur)
            elif upd % 5 == 0 or upd == 1:
                print(
                    f"upd {upd:3d}/{args.updates} | steps={total_env_steps:,} | soups={rec['train_raw_soups']:5.2f} | "
                    f"ent={rec['entropy']:.3f} | vloss={rec['v_loss']:6.1f} | roll={dt_roll:.2f}s upd={dt_upd:.2f}s",
                    flush=True,
                )

            with log_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")

    print(f"DONE {args.mode} seed={args.seed} | best_B={best_B:.3f} | total_time={time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "imp_a", "imp_b", "full", "self_spec", "cross_spec", "robust_cross"], default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--critic-hidden", type=int, default=320)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--ent-start", type=float, default=0.035)
    ap.add_argument("--ent-end", type=float, default=0.002)
    ap.add_argument("--shaping-scale", type=float, default=1.0)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-episodes", type=int, default=6)
    ap.add_argument("--init-actor", default=None)
    ap.add_argument("--fcp-dir", default=None)
    ap.add_argument("--out", default="runs/full_s42")
    args = ap.parse_args()
    train(args)
