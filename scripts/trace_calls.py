"""Count expensive policy operations on representative local conditions."""
import argparse
from collections import Counter
from functools import wraps
import json
from pathlib import Path

import paired_eval as pe
from budget_eval import tasks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    pe.init(args.src)
    import rl_rollout_planner as rp
    import response_search
    import nn_policy
    for module in (rp, response_search, nn_policy):
        assert Path(module.__file__).resolve().parent == pe.weights
    counts = Counter()

    def count(owner, name):
        original = getattr(owner, name)

        @wraps(original)
        def wrapper(*a, **kw):
            counts[name] += 1
            return original(*a, **kw)

        setattr(owner, name, wrapper)

    count(rp, "_plan_self_chunk")
    count(rp, "_select_cross_candidates")
    count(response_search, "route")
    count(nn_policy.NumpyRecurrentActor, "step")
    tests = [("multiroom-9502", "self"), ("known-multiroom", "delivery"),
             ("known-handoff", "balanced"), ("ring-9201", "noisy")]
    with args.output.open("x", encoding="utf-8") as out:
        for spec, style, role, seed, n in tasks(9100):
            if role or (spec["id"], style) not in tests:
                continue
            counts.clear()
            row = pe.evaluate((spec, style, role, seed, n))
            data = dict(map=spec["id"], style=style, role=role, episodes=n, seed=seed,
                        counts=dict(counts), orders=row["orders"])
            print(json.dumps(data), file=out, flush=True)
            print(spec["id"], style, dict(counts), flush=True)


if __name__ == "__main__":
    main()
