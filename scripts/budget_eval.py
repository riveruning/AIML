"""Run the 120-condition local proxy, one fresh Python process per condition.

--workers 1 gives an actual serial wall measurement. With more workers the
sum of condition times includes contention. Neither measures the official OJ.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

from compare_paired import KNOWN, scores, read_rows


def tasks(seed):
    import paired_eval as pe
    public = json.loads((pe.ROOT / "public-maps.json").read_text())
    new = [pe.generate(f, seed+100*j+i) for j, f in enumerate(pe.FAMILIES) for i in (1, 2)]
    for maps, styles in ((new, ("self", "delivery", "noisy")),
                         (public, ("self", "balanced", "delivery", "frozen"))):
        for style in styles:
            for spec in maps:
                for role in ([0] if style == "self" else [0, 1]):
                    yield (spec, style, role, seed+1000*role, 16)


def run(src, task):
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-B", __file__, "--child", "--src", str(src)],
                          input=json.dumps(task), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    row = json.loads(proc.stdout)
    row["condition_wall"] = dt
    return row


def report(path):
    rows = read_rows(path)
    if not rows:
        return
    for known in (True, False):
        for own in (True, False):
            group = [r for r in rows.values()
                     if (r["map"] in KNOWN) == known and (r["style"] == "self") == own]
            if group:
                print("known" if known else "new", "self" if own else "cross", len(group),
                      "agent / total (s)", *(round(sum(r[k] for r in group),2)
                                              for k in ("agent_wall","condition_wall")))
    print("n", len(rows), "sum (s)", {k: round(sum(r[k] for r in rows.values()), 3)
          for k in ("cpu", "agent_wall", "condition_wall")})
    print("max (s)", {k: round(max(r[k] for r in rows.values()), 3)
          for k in ("init_wall", "peak_wall", "agent_wall", "condition_wall")})
    if len(rows) == 120:
        print("self cross transfer B", *(round(s, 4) for s in scores(rows)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path(__file__).resolve().parents[1]/"src")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=9100)
    p.add_argument("--output", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.child:
        import paired_eval as pe
        pe.init(args.src)
        print(json.dumps(pe.evaluate(json.load(sys.stdin))))
    elif args.report:
        report(args.report)
    else:
        if not args.output:
            p.error("--output is required")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        with args.output.open("x", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(run, args.src, task) for task in tasks(args.seed)]
            assert len(jobs) == 120
            for job in as_completed(jobs):
                print(json.dumps(job.result()), file=out, flush=True)
        print("workers", args.workers, "elapsed (s)", round(time.perf_counter()-t, 2))
        report(args.output)


if __name__ == "__main__":
    main()
