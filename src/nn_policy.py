"""Pure-NumPy recurrent (MLP + ResBlock + GRU) policy inference over macro-actions.

Matches the JAX training network bit-for-bit (within float32 ~1e-5 tolerance).
Zero JAX/PyTorch runtime dependency for ultra-fast, portable OJ CPU inference.
"""
import ctypes
import os
import numpy as np


def _limit_blas_threads():
    """Prevent OpenBLAS/MKL thread-spawning thrash on tiny (B<=16, 256) CPU matmuls inside 1-CPU OJ containers."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(limits=1)
    except Exception:
        pass
    try:
        # On Linux containers, find any already-loaded OpenBLAS/MKL shared library via /proc/self/maps
        if os.path.exists("/proc/self/maps"):
            seen = set()
            with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as fp:
                for line in fp:
                    if ("openblas" in line or "mkl_rt" in line) and ".so" in line:
                        path = line.strip().split()[-1]
                        if path not in seen and os.path.exists(path):
                            seen.add(path)
                            try:
                                lib = ctypes.CDLL(path)
                                for fn in ("openblas_set_num_threads", "scipy_openblas_set_num_threads",
                                           "scipy_openblas_set_num_threads64_", "MKL_Set_Num_Threads"):
                                    if hasattr(lib, fn):
                                        getattr(lib, fn)(1)
                            except Exception:
                                pass
    except Exception:
        pass


_limit_blas_threads()


_HALF = np.float32(0.5)
_ONE = np.float32(1.0)
_EPS = np.float32(1e-5)
_NEG_INF = np.float32(-1e9)


def _sigmoid(x):
    return _HALF + _HALF * np.tanh(_HALF * x)


def _silu(x):
    return x * (_HALF + _HALF * np.tanh(_HALF * x))


def _layer_norm(x, scale, bias):
    inv_d = np.float32(1.0 / x.shape[-1])
    mean = x.sum(axis=-1, keepdims=True) * inv_d
    diff = x - mean
    var = (diff * diff).sum(axis=-1, keepdims=True) * inv_d
    return diff * (scale / np.sqrt(var + _EPS)) + bias


class NumpyRecurrentActor:
    """Batch-vectorized NumPy GRU actor for LAB4 inference."""

    def __init__(self, weights_path_or_dict):
        if isinstance(weights_path_or_dict, dict):
            self.w = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in weights_path_or_dict.items()}
        else:
            with np.load(weights_path_or_dict, allow_pickle=False) as data:
                self.w = {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files}
        self.in_dim = int(self.w["in_w"].shape[0])
        self.hidden_dim = int(self.w["gru_bg"].shape[0] // 3)
        self.num_actions = int(self.w["head_b"].shape[0])

    def init_hidden(self, batch_size):
        return np.zeros((batch_size, self.hidden_dim), dtype=np.float32)

    def step(self, obs_batch, valid_mask, hidden):
        """
        obs_batch: (B, F) float32
        valid_mask: (B, A) bool
        hidden: (B, H) float32
        Returns: masked_logits (B, A), new_hidden (B, H)
        """
        w = self.w
        x = obs_batch.astype(np.float32, copy=False)
        # Backward compatibility: allow 112-dim v2 FCP/test checkpoints to run seamlessly on 128-dim v3 obs!
        if x.shape[-1] == 128 and self.in_dim == 112:
            x = np.concatenate([x[..., :96], valid_mask.astype(np.float32)], axis=-1)
        # Input block
        x = x @ w["in_w"] + w["in_b"]
        x = _silu(_layer_norm(x, w["in_ln_s"], w["in_ln_b"]))
        # Residual block
        r = x @ w["res_w"] + w["res_b"]
        x = x + _silu(_layer_norm(r, w["res_ln_s"], w["res_ln_b"]))
        # GRU cell (fused z+rg sigmoid, strictly float32!)
        gx = x @ w["gru_wx"] + w["gru_bg"]
        gh = hidden @ w["gru_wh"] + w["gru_bh"]
        H = self.hidden_dim
        H2 = 2 * H
        z_rg = _sigmoid(gx[:, :H2] + gh[:, :H2])
        z = z_rg[:, :H]
        rg = z_rg[:, H:]
        n = np.tanh(gx[:, H2:] + rg * gh[:, H2:])
        new_h = (_ONE - z) * n + z * hidden
        # Policy head
        logits = new_h @ w["head_w"] + w["head_b"]
        masked = np.where(valid_mask, logits, _NEG_INF)
        return masked, new_h

    def act_greedy_or_sample(self, obs_batch, valid_mask, hidden, temperature=0.0, rngs=None):
        logits, new_h = self.step(obs_batch, valid_mask, hidden)
        if temperature <= 1e-6 or rngs is None:
            actions = np.argmax(logits, axis=-1).astype(int).tolist()
            return actions, new_h
        scaled = (logits / float(temperature)).astype(np.float64)
        scaled = scaled - scaled.max(axis=-1, keepdims=True)
        probs = np.exp(scaled)
        probs = np.where(valid_mask, probs, 0.0)
        sums = probs.sum(axis=-1, keepdims=True)
        probs = np.where(sums > 0, probs / np.maximum(sums, 1e-12), valid_mask.astype(np.float64) / np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1.0))
        probs = probs / probs.sum(axis=-1, keepdims=True)
        actions = [int(r.choice(self.num_actions, p=p)) for r, p in zip(rngs, probs)]
        return actions, new_h
