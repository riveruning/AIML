"""Probe NumPy thread settings with and without pre-importing the wheel."""
from pathlib import Path
import ctypes
import os
import sys
import time

src = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(src))
if "--numpy-dir" in sys.argv:
    sys.path.insert(1, str(Path(sys.argv[sys.argv.index("--numpy-dir")+1]).resolve()))
if '--preload' in sys.argv:
    import numpy
import submission
import numpy as np
assert Path(submission.__file__).resolve().parent == src
root = Path(np.__file__).resolve().parents[1]/'numpy.libs'
lib = ctypes.CDLL(str(next(root.glob('*openblas*'))))
getter = next(getattr(lib, name) for name in (
    'scipy_openblas_get_num_threads64_', 'scipy_openblas_get_num_threads',
    'openblas_get_num_threads64_', 'openblas_get_num_threads') if hasattr(lib, name))
print("numpy", np.__version__, 'OpenBLAS env', os.getenv('OPENBLAS_NUM_THREADS'), 'actual', getter())
agent = submission.Agent(src)
actor = agent.actor_cross
h = actor.init_hidden(16)
v = np.ones((16,16), dtype=np.bool_)
x = np.zeros((16,128), dtype=np.float32)
start = time.perf_counter()
cpu = time.process_time()
for i in range(200):
    actor.step(x,v,h)
print('B=16, 200 calls', 'wall', time.perf_counter()-start, 'cpu', time.process_time()-cpu)
if getter() != 1:
    raise SystemExit('Actual NumPy thread count is greater than 1.')
