"""Package final OJ submission ZIP (single, ensemble, or dual-specialist + RL-MPC) and verify."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

LAB4_ROOT = Path(__file__).resolve().parents[1]


def build_zip(out_zip, weight_paths=None, self_weights=None, cross_weights=None,
              portfolio=None, cross_ensemble=None, temperature=0.0, use_rollout=False, self_rollout=True,
              cross_rollout=False, rl_cross_rollout=False, rollout_horizon=30, rl_rollout_horizon=18,
              rollout_prior=0.25, self_chunk_len=48, self_lookahead=68, self_samples=14,
              also_stage_to_src=False, fast_env=False):
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        for fname in ("submission.py", "kitchen_core.py", "nn_policy.py", "rl_rollout_planner.py",
                      "route_policy.py", "routes.json", "response_search.py"):
            shutil.copy2(LAB4_ROOT / "src" / fname, stage / fname)
        if self_weights and cross_weights:
            # Deduplicate identical source paths into clean artifact filenames
            src_to_name = {}

            def _add_w(p_str, preferred):
                p = Path(p_str).resolve()
                if p not in src_to_name:
                    shutil.copy2(p, stage / preferred)
                    src_to_name[p] = preferred
                return src_to_name[p]

            sw_name = _add_w(self_weights, "self_weights.npz")
            cw_name = _add_w(cross_weights, "cross_weights.npz")
            port_names = []
            for idx, pp in enumerate(portfolio or [self_weights, cross_weights]):
                port_names.append(_add_w(pp, f"port_weights_{idx}.npz"))
            ens_names = []
            for idx, ep in enumerate(cross_ensemble or [cross_weights]):
                ens_names.append(_add_w(ep, f"ens_weights_{idx}.npz"))

            cfg = {
                "self_weights": sw_name,
                "cross_weights": cw_name,
                "self_portfolio": port_names,
                "cross_ensemble": ens_names,
                "use_rollout": bool(use_rollout),
                "self_rollout": bool(self_rollout),
                "cross_rollout": bool(cross_rollout),
                "rl_cross_rollout": bool(rl_cross_rollout),
                "rollout_horizon": int(rollout_horizon),
                "rl_rollout_horizon": int(rl_rollout_horizon),
                "rollout_prior": float(rollout_prior),
                "self_chunk_len": int(self_chunk_len),
                "self_lookahead": int(self_lookahead),
                "self_samples": int(self_samples),
                "temperature": float(temperature),
            }
        else:
            w_names = []
            for idx, wp in enumerate(weight_paths):
                wp = Path(wp)
                dst_name = "model_weights.npz" if len(weight_paths) == 1 else f"model_weights_{idx}.npz"
                shutil.copy2(wp, stage / dst_name)
                w_names.append(dst_name)
            cfg = {
                "weights": w_names,
                "use_rollout": bool(use_rollout),
                "self_rollout": bool(self_rollout),
                "cross_rollout": bool(cross_rollout),
                "rl_cross_rollout": bool(rl_cross_rollout),
                "rollout_horizon": int(rollout_horizon),
                "rollout_prior": float(rollout_prior),
                "temperature": float(temperature),
            }
        (stage / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        if also_stage_to_src:
            # Sync weights + config.json into LAB4/src/ so `eval_bench.py --policy submission` evaluates exact ZIP!
            for old_npz in (LAB4_ROOT / "src").glob("*.npz"):
                old_npz.unlink()
            for f in stage.glob("*.npz"):
                shutil.copy2(f, LAB4_ROOT / "src" / f.name)
            shutil.copy2(stage / "config.json", LAB4_ROOT / "src" / "config.json")

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(stage.rglob("*")):
                if f.is_file():
                    zf.write(f, arcname=f.relative_to(stage).as_posix())

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    sha256 = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    print(f"Built ZIP: {out_zip} ({size_mb:.2f} MiB, sha256={sha256})")
    assert size_mb < 512, "ZIP exceeds 512 MiB!"

    with tempfile.TemporaryDirectory() as vdir:
        with zipfile.ZipFile(out_zip, "r") as zf:
            names = zf.namelist()
            print(f"ZIP contents ({len(names)} files): {names}")
            assert "submission.py" in names, "submission.py missing from ZIP root!"
            assert len(names) <= 2000, "Too many files!"
            assert sum(i.file_size for i in zf.infolist()) <= 512 * 1024**2
            zf.extractall(vdir)
        test_code = f"""
import sys, json, numpy as np
sys.path.insert(0, {repr(vdir)})
from submission import Agent
from pathlib import Path
for module in ("submission", "nn_policy", "rl_rollout_planner", "kitchen_core", "route_policy"):
    assert Path(sys.modules[module].__file__).resolve().parent == Path({repr(vdir)}).resolve()
if {fast_env!r}:
    sys.path.append({repr(str(LAB4_ROOT / "scripts"))})
    from fast_env import FastOvercookedEnv
    class Engine:
        def __init__(self, spec):
            self.spec = spec
        def reset(self, case):
            self.envs = [FastOvercookedEnv(self.spec) for _ in case["env_seeds"]]
            return [e.reset(np.random.default_rng(seed), case["random_spawn"],
                            case["swap_starts"] and i%2 == 1)
                    for i,(e,seed) in enumerate(zip(self.envs,case["env_seeds"]))]
        def step(self, a, b):
            return [e.step(x,y)[0] for e,x,y in zip(self.envs,a,b)], None, None
    print("Smoke test engine: FastOvercookedEnv (local proxy)")
else:
    sys.path.append({repr(str(LAB4_ROOT / "src"))})
    from arena.engine import Engine
maps = json.loads(open({repr(str(LAB4_ROOT / "public-maps.json"))}, encoding="utf-8").read())
for m in [maps[0], maps[2], maps[4], maps[9]]:
    eng = Engine(m)
    obs = eng.reset(dict(env_seeds=[1, 2, 3, 4], random_spawn=(m["source"]=="generated"), swap_starts=False))
    a0 = Agent({repr(vdir)}); a1 = Agent({repr(vdir)})
    a0.reset([10, 11, 12, 13], 0); a1.reset([20, 21, 22, 23], 1)
    first_act = a0.act_batch(obs)
    a0.reset([10, 11, 12, 13], 0)
    second_act = a0.act_batch(obs)
    assert first_act == second_act, f"Reset not reproducible: {{first_act}} vs {{second_act}}"
    for _ in range(25):
        x0 = a0.act_batch(obs); x1 = a1.act_batch(obs)
        assert len(x0) == 4 and len(x1) == 4
        assert all(type(x) is int and 0 <= x < 6 for x in x0 + x1)
        obs, _, _ = eng.step(x0, x1)
# Strict episode-independence check (lab4.pdf p.3): B=1 must match episode 0 inside B=4 bit-for-bit!
m_ind = maps[9]
eng4 = Engine(m_ind); obs4 = eng4.reset(dict(env_seeds=[11, 22, 33, 44], random_spawn=True, swap_starts=False))
eng1 = Engine(m_ind); obs1 = eng1.reset(dict(env_seeds=[11], random_spawn=True, swap_starts=False))
a4_0, a4_1 = Agent({repr(vdir)}), Agent({repr(vdir)})
a1_0, a1_1 = Agent({repr(vdir)}), Agent({repr(vdir)})
a4_0.reset([101, 102, 103, 104], 0); a4_1.reset([201, 202, 203, 204], 1)
a1_0.reset([101], 0); a1_1.reset([201], 1)
for t_chk in range(100):
    b4_0, b4_1 = a4_0.act_batch(obs4), a4_1.act_batch(obs4)
    b1_0, b1_1 = a1_0.act_batch(obs1), a1_1.act_batch(obs1)
    assert b4_0[0] == b1_0[0] and b4_1[0] == b1_1[0], f"Episode-independence failed at t={{t_chk}}: {{b4_0[0], b4_1[0]}} vs {{b1_0[0], b1_1[0]}}"
    obs4, _, _ = eng4.step(b4_0, b4_1)
    obs1, _, _ = eng1.step(b1_0, b1_1)
print("ISOLATED ZIP + STRICT EPISODE-INDEPENDENCE VERIFICATION PASSED!")
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", test_code], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="*", default=None)
    ap.add_argument("--self-weights", default=None)
    ap.add_argument("--cross-weights", default=None)
    ap.add_argument("--portfolio", nargs="*", default=None)
    ap.add_argument("--cross-ensemble", nargs="*", default=None)
    ap.add_argument("--out", default="submission_bundle.zip")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--use-rollout", action="store_true")
    ap.add_argument("--self-rollout", action="store_true")
    ap.add_argument("--cross-rollout", action="store_true")
    ap.add_argument("--rl-cross-rollout", action="store_true")
    ap.add_argument("--rollout-horizon", type=int, default=30)
    ap.add_argument("--rl-rollout-horizon", type=int, default=18)
    ap.add_argument("--rollout-prior", type=float, default=0.25)
    ap.add_argument("--self-chunk-len", type=int, default=48)
    ap.add_argument("--self-lookahead", type=int, default=68)
    ap.add_argument("--self-samples", type=int, default=14)
    ap.add_argument("--sync-src", action="store_true")
    ap.add_argument("--fast-env", action="store_true", help="Use local NumPy simulator for smoke tests only")
    args = ap.parse_args()
    build_zip(
        args.out, weight_paths=args.weights,
        self_weights=args.self_weights, cross_weights=args.cross_weights,
        portfolio=args.portfolio, cross_ensemble=args.cross_ensemble,
        temperature=args.temperature,
        use_rollout=args.use_rollout, self_rollout=args.self_rollout,
        cross_rollout=args.cross_rollout, rl_cross_rollout=args.rl_cross_rollout,
        rollout_horizon=args.rollout_horizon, rl_rollout_horizon=args.rl_rollout_horizon,
        rollout_prior=args.rollout_prior,
        self_chunk_len=args.self_chunk_len, self_lookahead=args.self_lookahead,
        self_samples=args.self_samples,
        also_stage_to_src=args.sync_src, fast_env=args.fast_env,
    )
