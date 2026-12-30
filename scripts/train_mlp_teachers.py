"""Train authentic 2-layer tanh MLP feature_tensor PPO teachers matching src/policy_lib.py ReferenceAgent(mode='ppo').

Uses pure NumPy rollouts + JAX/Optax JIT PPO updates in parallel across all 10 known maps!
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fast_env import FastOvercookedEnv
from policy_lib import feature_tensor, map_signature


def _train_one_map(args):
    spec, seed, updates, out_dir = args
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    import optax

    rng = np.random.default_rng(seed)
    env0 = FastOvercookedEnv(spec)
    obs0 = env0.reset(rng, random_spawn=(spec["source"] == "generated"), swap_starts=False)
    obs0_sig = dict(obs0)
    obs0_sig["walls"] = np.asarray(obs0["walls"]).astype(int).tolist()
    sig = map_signature(obs0_sig)
    d_in = int(feature_tensor(obs0, 0).size)
    H = 64

    def orth(key, shape, scale=np.sqrt(2.0)):
        a = jax.random.normal(key, shape)
        if shape[0] >= shape[1]:
            q, r = jnp.linalg.qr(a)
            d = jnp.sign(jnp.diag(r))
            q = q * jnp.where(d == 0, 1.0, d)
            return (q * scale).astype(jnp.float32)
        q, r = jnp.linalg.qr(a.T)
        d = jnp.sign(jnp.diag(r))
        q = q * jnp.where(d == 0, 1.0, d)
        return (q.T * scale).astype(jnp.float32)

    ks = jax.random.split(jax.random.PRNGKey(seed), 8)
    params = {
        "actor_0.kernel": orth(ks[0], (d_in, H)), "actor_0.bias": jnp.zeros((H,), jnp.float32),
        "actor_1.kernel": orth(ks[1], (H, H)), "actor_1.bias": jnp.zeros((H,), jnp.float32),
        "policy.kernel": orth(ks[2], (H, 6), 0.01), "policy.bias": jnp.zeros((6,), jnp.float32),
        "c0.w": orth(ks[3], (d_in, H)), "c0.b": jnp.zeros((H,), jnp.float32),
        "c1.w": orth(ks[4], (H, H)), "c1.b": jnp.zeros((H,), jnp.float32),
        "val.w": orth(ks[5], (H, 1), 1.0), "val.b": jnp.zeros((1,), jnp.float32),
    }

    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(5e-4, eps=1e-5))
    opt_state = opt.init(params)

    def forward_jax(p, x):
        h = jnp.tanh(jnp.tanh(x @ p["actor_0.kernel"] + p["actor_0.bias"]) @ p["actor_1.kernel"] + p["actor_1.bias"])
        lgs = h @ p["policy.kernel"] + p["policy.bias"]
        vh = jnp.tanh(jnp.tanh(x @ p["c0.w"] + p["c0.b"]) @ p["c1.w"] + p["c1.b"])
        vs = (vh @ p["val.w"] + p["val.b"])[..., 0]
        return lgs, vs

    @jax.jit
    def ppo_step(p, os_st, x, a, old_lp, adv, ret):
        def loss_fn(pp):
            lgs, vs = forward_jax(pp, x)
            lp_all = jax.nn.log_softmax(lgs, axis=-1)
            probs = jnp.exp(lp_all)
            nlp = jnp.take_along_axis(lp_all, a[:, None], axis=-1)[:, 0]
            ratio = jnp.exp(nlp - old_lp)
            pg = jnp.mean(jnp.maximum(-adv * ratio, -adv * jnp.clip(ratio, 0.8, 1.2)))
            vl = 0.5 * jnp.mean((vs - ret) ** 2)
            ent = -jnp.mean(jnp.sum(probs * lp_all, axis=-1))
            return pg + 0.5 * vl - 0.015 * ent
        grads = jax.grad(loss_fn)(p)
        u, nos = opt.update(grads, os_st, p)
        return optax.apply_updates(p, u), nos

    n_envs = 8
    T = 400
    envs = [FastOvercookedEnv(spec) for _ in range(n_envs)]
    best_soups = -1.0
    best_w = None

    for upd in range(1, updates + 1):
        sh_coef = max(0.0, 1.0 - (upd - 1) / max(updates * 0.65, 1.0))
        pn = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
        obs_list = [e.reset(rng, random_spawn=(spec["source"] == "generated"), swap_starts=(i % 2 == 1))
                    for i, e in enumerate(envs)]
        obs_buf = np.empty((T, n_envs * 2, d_in), dtype=np.float32)
        act_buf = np.empty((T, n_envs * 2), dtype=np.int32)
        lp_buf = np.empty((T, n_envs * 2), dtype=np.float32)
        val_buf = np.empty((T, n_envs * 2), dtype=np.float32)
        rew_buf = np.empty((T, n_envs * 2), dtype=np.float32)
        ep_soups = np.zeros(n_envs, dtype=np.float32)

        for t in range(T):
            feats = np.empty((n_envs * 2, d_in), dtype=np.float32)
            for i, o in enumerate(obs_list):
                feats[2 * i] = feature_tensor(o, 0).reshape(-1)
                feats[2 * i + 1] = feature_tensor(o, 1).reshape(-1)
            h = np.tanh(np.tanh(feats @ pn["actor_0.kernel"] + pn["actor_0.bias"]) @ pn["actor_1.kernel"] + pn["actor_1.bias"])
            lgs = h @ pn["policy.kernel"] + pn["policy.bias"]
            vh = np.tanh(np.tanh(feats @ pn["c0.w"] + pn["c0.b"]) @ pn["c1.w"] + pn["c1.b"])
            vs = (vh @ pn["val.w"] + pn["val.b"])[:, 0]
            lgs_s = lgs - lgs.max(axis=-1, keepdims=True)
            ex = np.exp(lgs_s)
            probs = ex / ex.sum(axis=-1, keepdims=True)
            cdf = np.cumsum(probs, axis=-1)
            u = rng.random((n_envs * 2, 1))
            acts = np.clip((u > cdf).sum(axis=-1), 0, 5).astype(np.int32)
            lps = np.log(np.maximum(probs[np.arange(n_envs * 2), acts], 1e-12)).astype(np.float32)

            obs_buf[t] = feats; act_buf[t] = acts; lp_buf[t] = lps; val_buf[t] = vs
            nobs = []
            for i, e in enumerate(envs):
                no, sr, _, info = e.step(int(acts[2 * i]), int(acts[2 * i + 1]))
                ep_soups[i] += sr
                sh0, sh1 = float(info["shaped"][0]), float(info["shaped"][1])
                rew_buf[t, 2 * i] = 20.0 * sr + sh_coef * (sh0 + 0.3 * sh1)
                rew_buf[t, 2 * i + 1] = 20.0 * sr + sh_coef * (sh1 + 0.3 * sh0)
                nobs.append(no)
            obs_list = nobs

        mean_sp = float(ep_soups.mean())
        if mean_sp >= best_soups:
            best_soups = mean_sp
            best_w = {k: pn[k].copy() for k in ("actor_0.kernel", "actor_0.bias", "actor_1.kernel", "actor_1.bias", "policy.kernel", "policy.bias")}

        gamma, lam = 0.99, 0.95
        adv = np.zeros_like(rew_buf)
        gae = np.zeros(n_envs * 2, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            nv = val_buf[t + 1] if t < T - 1 else 0.0
            delta = rew_buf[t] + gamma * nv - val_buf[t]
            gae = delta + gamma * lam * gae
            adv[t] = gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        x_f = obs_buf.reshape(-1, d_in); a_f = act_buf.reshape(-1)
        lp_f = lp_buf.reshape(-1); adv_f = adv.reshape(-1); ret_f = ret.reshape(-1)
        N = x_f.shape[0]; mb = 800
        for _ in range(4):
            perm = rng.permutation(N)
            for s0 in range(0, N, mb):
                idx = perm[s0:s0 + mb]
                params, opt_state = ppo_step(
                    params, opt_state,
                    jnp.asarray(x_f[idx]), jnp.asarray(a_f[idx]),
                    jnp.asarray(lp_f[idx]), jnp.asarray(adv_f[idx]), jnp.asarray(ret_f[idx]),
                )

    fname = f"{spec['id']}.npz"
    np.savez(Path(out_dir) / fname, **best_w)
    return spec["id"], sig, fname, best_soups


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 101
    updates = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    out_dir = ROOT / f"runs/mlp_teacher_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    known = json.loads((ROOT / "public-maps.json").read_text())
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(10) as pool:
        res = pool.map(_train_one_map, [(m, seed + i * 17, updates, str(out_dir)) for i, m in enumerate(known)])
    models = {}
    for mid, sig, fname, sp in res:
        models[sig] = fname
        print(f"  {mid:18s}: best_self_soups={sp:5.2f} -> {fname}", flush=True)
    cfg = {"mode": "ppo", "style": "balanced", "models": models}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved ReferenceAgent(mode='ppo') teacher to {out_dir} in {time.perf_counter()-t0:.1f}s")
