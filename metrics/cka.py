from typing import Optional, Dict, Union

import numpy as np
import torch

from .base import BaseMetric


def _max_gpu_features(N, device='cuda'):
    gpu_mem = torch.cuda.get_device_properties(0).total_memory
    usable = int(gpu_mem * 0.35)
    gram_cost = N * N * 4 * 2
    remaining = usable - gram_cost
    if remaining <= 0:
        return 0
    return remaining // (N * 4)


def _gram_gpu(X, device='cuda'):
    # X @ X.T as a full float32 GEMM, never TF32. Several model modules set
    # torch.backends.cuda.matmul.allow_tf32 = True at import, so it is on in
    # most run processes, and on wide layers the TF32 product runs low:
    # SimVP hid.enc.5 (1000 x 3,276,800) gave a Gram diagonal 3.3% below
    # float64 and CKA up to 0.0017 low; with TF32 off, 1.8e-6. Same switch
    # as rsa.py and soft_matching_pairwise.py.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _gram_gpu_fp32(X, device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _gram_gpu_fp32(X, device='cuda'):
    # Call through _gram_gpu, which turns TF32 off around this.
    N, D = X.shape
    # Budget against FREE memory, not the card's total. These GPUs are
    # shared and our own process already holds the extracted features, so a
    # fraction of total_memory is not a fraction of what we can have. Sizing
    # off total gave chunk = 0.3*44.45GiB/(D*4) = 840 rows at D=4,260,096,
    # i.e. a 13.33 GiB allocation with 11.84 GiB free -> OOM.
    free = torch.cuda.mem_get_info()[0]
    if N * D * 4 < free * 0.35:
        Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
        return Xt @ Xt.T

    K = torch.zeros(N, N, dtype=torch.float32, device=device)
    # Two chunks are live at once (Xi and Xj) plus their product, so take a
    # quarter of what is free after K, and halve on OOM. Chunking is exact:
    # K is identical whatever the chunk size, only the schedule changes.
    chunk = max(1, int(torch.cuda.mem_get_info()[0] * 0.25 / (D * 4)))
    while True:
        try:
            for i in range(0, N, chunk):
                Xi = torch.as_tensor(
                    np.ascontiguousarray(X[i:i + chunk]),
                    dtype=torch.float32, device=device)
                for j in range(i, N, chunk):
                    Xj = torch.as_tensor(
                        np.ascontiguousarray(X[j:j + chunk]),
                        dtype=torch.float32, device=device)
                    block = Xi @ Xj.T
                    K[i:i + chunk, j:j + chunk] = block
                    if i != j:
                        K[j:j + chunk, i:i + chunk] = block.T
            return K
        except torch.cuda.OutOfMemoryError:
            if chunk <= 1:
                raise
            chunk = max(1, chunk // 2)
            del Xi
            torch.cuda.empty_cache()
            print(f"[_gram_gpu] OOM, retrying with chunk={chunk}", flush=True)


def _sum64(A, B, rows=4096):
    """sum(A * B) in float64, a block of rows at a time."""
    s = torch.zeros((), dtype=torch.float64, device=A.device)
    for i in range(0, A.shape[0], rows):
        s += (A[i:i + rows].double() * B[i:i + rows].double()).sum()
    return s


def cka_from_grams(K, L, kk=None):
    """sum(K * L) / sqrt(sum(K * K) * sum(L * L)) for two centered GPU Grams.

    The sums run in float32, as before. For wide layers sum(K * K) *
    sum(L * L) overflows float32 (largest value 3.4e38): the denominator is
    inf and the score comes out as exactly 0.0. When the float32 numerator
    or denominator is not finite, or the denominator is not > 0, the same
    sums are redone in float64 from the same Grams. Every score that was
    finite before is unchanged, bit for bit. ``kk`` is sum(K * K) when the
    caller already has it.
    """
    if kk is None:
        kk = (K * K).sum()
    num = (K * L).sum()
    den = torch.sqrt(kk * (L * L).sum())
    if torch.isfinite(num) and torch.isfinite(den) and den > 0:
        return (num / den).item()
    den = torch.sqrt(_sum64(K, K) * _sum64(L, L))
    return (_sum64(K, L) / den).item()


def linear_cka(X, Y, backend='gpu'):
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)

    if backend == 'gpu' and torch.cuda.is_available():
        N = X.shape[0]
        D = max(X.shape[1], Y.shape[1])
        max_d = _max_gpu_features(N)
        if max_d > 0 and D > max_d:
            rng = np.random.RandomState(42)
            if X.shape[1] > max_d:
                idx_x = rng.choice(X.shape[1], max_d, replace=False)
                idx_x.sort()
                X = X[:, idx_x]
            if Y.shape[1] > max_d:
                rng_y = np.random.RandomState(42)
                idx_y = rng_y.choice(Y.shape[1], max_d, replace=False)
                idx_y.sort()
                Y = Y[:, idx_y]

    X = X - X.mean(0)
    Y = Y - Y.mean(0)

    if backend == 'gpu' and torch.cuda.is_available():
        try:
            K = _gram_gpu(X)
            L = _gram_gpu(Y)
            return cka_from_grams(K, L)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    K = X @ X.T
    L = Y @ Y.T
    num = (K * L).sum()
    denom = np.sqrt((K * K).sum() * (L * L).sum())
    return float(num / denom)


class CKAMetric(BaseMetric):

    def __init__(self, backend='gpu', **kwargs):
        super().__init__(**kwargs)
        self.backend = backend

    def compute_raw(self, source, target, **kwargs):
        return linear_cka(source, target, backend=self.backend)

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        src = test_source if test_source is not None else source
        tgt = test_target if test_target is not None else target
        if src.ndim > 2:
            src = src.reshape(src.shape[0], -1)
        if tgt.ndim > 2:
            tgt = tgt.reshape(tgt.shape[0], -1)
        assert src.ndim == 2, f"source must be 2D, got {src.shape}"
        assert tgt.ndim == 2, f"target must be 2D, got {tgt.shape}"
        assert src.shape[0] == tgt.shape[0], "number of conditions must match"
        score = self.compute_raw(src, tgt)
        return {'cka': score}
