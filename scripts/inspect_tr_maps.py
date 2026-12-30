"""Inspect training-only generated maps (seeds 1..3) to check bridge/handoff geometry."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arena.maps import FAMILIES, generate
import kitchen_core as kc

for fam in FAMILIES:
    for s in (1, 2):
        spec = generate(fam, s, name=f"tr-{fam}-{s}")
        # Build walls/objects like FastOvercookedEnv
        grid = spec["grid"]
        h, w = len(grid), len(grid[0])
        walls = np.zeros((h, w), dtype=np.uint8)
        objs = np.ones((h, w), dtype=np.uint8)
        mp = {" ": 1, "W": 2, "O": 4, "B": 6, "X": 7, "P": 8}
        for y, row in enumerate(grid):
            for x, ch in enumerate(row):
                objs[y, x] = mp[ch]
                if ch != " ":
                    walls[y, x] = 1
        geo = kc.MapGeo(walls, objs)
        print(f"{spec['id']:16s} | {w}x{h} floor={geo.n_floor:2d} comps={geo.num_comps} pots={len(geo.pots)} "
              f"shared={len(geo.shared_counters)} bridge={len(geo.bridge_counters)} "
              f"room_OP={geo.room_OP} room_BPX={geo.room_BPX}")
