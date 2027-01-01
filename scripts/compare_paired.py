"""Compare matched paired_eval logs with equal family weights (local proxy only)."""
import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
KNOWN = {m["id"] for m in json.loads((ROOT / "public-maps.json").read_text())}


def read_rows(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["map"], row["style"], row["role"], row["seed"]
        if key in rows:
            raise ValueError(f"Repeated condition: {key}")
        rows[key] = row
    return rows


def scores(rows):
    maps = {}
    for row in rows.values():
        family, modes = maps.setdefault(row["map"], (row["family"], {}))
        if family != row["family"]:
            raise ValueError("Inconsistent family")
        modes.setdefault(row["style"], {})[row["role"]] = mean(row["orders"])
    tracks = [{}, {}, {}]
    partners = {}
    for name, (family, modes) in maps.items():
        if "self" not in modes or len(modes) < 2:
            raise ValueError("Need self and cross-play on every map")
        # The full suite uses three partners on public maps and two on new maps.
        expected = partners.setdefault(name in KNOWN, set(modes))
        if expected != set(modes) or any(set(v) != {0, 1} for k,v in modes.items() if k != "self"):
            raise ValueError("Unequal partner or role coverage")
        own = modes["self"][0]
        cross = mean(mean(v.values()) for k, v in modes.items() if k != "self")
        if name in KNOWN:
            tracks[0].setdefault(family, []).append(own)
            tracks[1].setdefault(family, []).append(cross)
        else:
            tracks[2].setdefault(family, []).append((own+cross)/2)
    if any(len(group) != 5 for group in tracks):
        raise ValueError("Need all five families on all tracks")
    a,b,c = (mean(mean(v) for v in group.values()) for group in tracks)
    return a,b,c,(2*a+3*b+2*c)/7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    old, new = read_rows(args.before), read_rows(args.after)
    if old.keys() != new.keys():
        raise ValueError("Conditions differ")
    changes = {}
    for k, row in old.items():
        for a,b in zip(row["orders"],new[k]["orders"],strict=True):
            changes.setdefault(k[1],[]).append(b-a)
    print("Local proxy         self    cross   transfer        B")
    for label, rows in (("before",old), ("after",new)):
        print(f"{label:16}", *(f"{n:8.4f}" for n in scores(rows)))
    changes["overall"] = [x for xs in changes.values() for x in xs]
    for style, ds in changes.items():
        print(f"{style:10} n={len(ds):4} delta={sum(ds):+4} wins={sum(x>0 for x in ds):3} losses={sum(x<0 for x in ds):3}")


if __name__ == "__main__":
    main()
