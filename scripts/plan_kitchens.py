"""Produce verified joint routes from the public kitchen layouts offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from fast_env import FastOvercookedEnv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAPS = json.loads((ROOT / "public-maps.json").read_text())
WORK = ROOT.parent / "submissions" / "lab4-v11"


def verify(m, actions):
    env = FastOvercookedEnv(m)
    env.reset(np.random.default_rng(0), random_spawn=False)
    env.dirs = [0, 0]
    stamps = []
    assert 0 < len(actions) <= 800 and len(actions) % 2 == 0
    for a,b in zip(actions[::2], actions[1::2]):
        _, rew, _, _ = env.step(int(a), int(b))
        stamps.extend([env.t]*int(rew))
    return stamps


def choose(stitched, folders, target):
    """Replay on the public layouts. Prefer more deliveries, then earlier finishes."""
    banks = [json.loads(f.read_text()) for f in stitched]
    result = []
    for m in MAPS:
        routes = [r for rows in banks for r in rows if r["grid"] == m["grid"]]
        for folder in folders:
            routes.extend(json.loads(f.read_text()) for f in sorted(folder.glob(m["id"]+"_*.json")))
        best = None
        for route in routes:
            assert route["grid"] == m["grid"] and route["starts"] == m["starts"]
            stamps = verify(m,route["actions"])
            if not stamps:
                continue
            value = len(stamps),-stamps[-1]
            if best is None or value > best[0]:
                best = value, route["actions"]
        if not best:
            raise ValueError(f"No successful trajectory for {m['id']}")
        print(m["id"], best[0][0], -best[0][1])
        result.append(dict(grid=m["grid"],starts=m["starts"],actions=best[1]))
    target.write_text(json.dumps(result))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--java-home", type=Path)
    ap.add_argument("--width", default=2000, type=int)
    ap.add_argument("--workers", default=4, type=int)
    ap.add_argument("--variants", nargs="+", type=int, default=[0,1,2])
    ap.add_argument("--maps", nargs="+", default=[m["id"] for m in MAPS])
    ap.add_argument("--folder", default="beam")
    ap.add_argument("--select", nargs="+", type=Path, help="Stitched layouts to compare")
    ap.add_argument("--banks", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=WORK/"selected.json")
    args = ap.parse_args()
    if args.select:
        choose(args.select,args.banks,args.out)
        return
    out = WORK / args.folder
    out.mkdir(parents=True, exist_ok=True)
    jdk = args.java_home/"bin" if args.java_home else Path()
    subprocess.run([str(jdk/"javac"), "-d", str(out), str(ROOT/"scripts/JointSearch.java")], check=True)

    def solve(job):
        m, v = job
        command = [str(jdk/"java"), "-Xmx256m", "-cp", str(out), "JointSearch",
                   str(args.width), str(v), *[str(j) for p in m["starts"] for j in p], *m["grid"]]
        answer = subprocess.check_output(command, text=True).strip().split()
        if len(answer)<3:
            print(m["id"], v, "no route")
            return
        actions = answer[2]
        stamps = verify(m, actions)
        rec = dict(grid=m["grid"], starts=m["starts"], actions=actions, stamps=stamps)
        (out/f"{m['id']}_{args.width}_{v}.json").write_text(json.dumps(rec))
        print(m["id"], v, len(stamps), stamps[-1] if stamps else None, flush=True)
    jobs = [(m, v) for m in MAPS if m["id"] in args.maps for v in args.variants]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(solve, jobs))


if __name__ == "__main__":
    main()
