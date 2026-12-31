"""
Chunked kernel ridge regression.

Same math as ``KernelRidgeMetric`` — the only change is how the kernel
matrix K = X @ X.T is accumulated.  Instead of materialising the full
(N, D) slice per FIR delay (which is ``N * D * 8`` bytes in float64),
we partition the D axis into blocks of width ``d_chunk`` and sum the
per-block gemms:

    K = X @ X.T
      = [X1 | X2 | … | Xk] @ [X1 | X2 | … | Xk].T
      = X1 @ X1.T + X2 @ X2.T + … + Xk @ Xk.T

Every entry K[i, j] is the dot product of row i and row j; a dot
product splits across any partition of the feature axis.  The final K
is bit-for-bit equivalent to the single-shot gemm (modulo fp reduction
order, ≈ 1e-12 relative on typical data).

This lets K be built on tight RAM budgets — the per-block working set
is ``N * d_chunk * 8`` bytes instead of ``N * D * 8``.  It pairs well
with memmap-backed feature arrays (extractor_wrapper): the feature
matrix lives on disk, the kernel accumulator lives in RAM, and only
one column slab is paged in at a time.

The public interface matches ``KernelRidgeMetric`` exactly; downstream
alpha search and solve are unchanged.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .kernel_ridge import KernelRidgeMetric, _DEFAULT_ALPHAS


class ChunkedKernelRidgeMetric(KernelRidgeMetric):
    """Kernel ridge with D-axis chunked kernel accumulation.

    Parameters
    ----------
    d_chunk : int
        Width of each D-axis block (columns per partial gemm).  Peak
        per-block working set is ``N * d_chunk * 8`` bytes (float64).
        Default 16384 → ~5 GB per block at N=37k.
    Other parameters are inherited from ``KernelRidgeMetric``.
    """

    def __init__(
        self,
        delays: List[int] = [0, 1, 2, 3],
        subsample_rate: Optional[int] = None,
        alpha_options: List[float] = _DEFAULT_ALPHAS,
        val_fraction: float = 0.1,
        ceiling: Optional[np.ndarray] = None,
        d_chunk: int = 16384,
    ):
        super().__init__(
            delays=delays,
            subsample_rate=subsample_rate,
            alpha_options=alpha_options,
            val_fraction=val_fraction,
            ceiling=ceiling,
        )
        if d_chunk <= 0:
            raise ValueError(f"d_chunk must be positive; got {d_chunk}.")
        self.d_chunk = int(d_chunk)

    # ------------------------------------------------------------------
    # Override kernel accumulation: partition the D axis.
    # ------------------------------------------------------------------
    def _kernel_incremental(
        self,
        X_a: np.ndarray,
        idx_a: np.ndarray,
        X_b: Optional[np.ndarray] = None,
        idx_b: Optional[np.ndarray] = None,
        means_a: Optional[list] = None,
        means_b: Optional[list] = None,
    ) -> np.ndarray:
        symmetric = X_b is None
        if symmetric:
            X_b, idx_b, means_b = X_a, idx_a, means_a

        Na, Nb = len(idx_a), len(idx_b)
        D = X_a.shape[1]
        W = self.d_chunk
        K = np.zeros((Na, Nb), dtype=np.float64)

        for i, d in enumerate(self.delays):
            rows_a = idx_a - d
            rows_b = idx_b - d
            mean_a_i = means_a[i] if means_a is not None else None
            mean_b_i = means_b[i] if means_b is not None else None

            for ds in range(0, D, W):
                de = min(ds + W, D)
                # Fancy-index rows + slice cols in one step — for a
                # memmap this pages in only the required (rows × cols)
                # block, not the full row width.
                ba = np.asarray(X_a[rows_a, ds:de]).astype(np.float64)
                if mean_a_i is not None:
                    ba -= mean_a_i[ds:de]

                if symmetric:
                    K += ba @ ba.T
                else:
                    bb = np.asarray(X_b[rows_b, ds:de]).astype(np.float64)
                    if mean_b_i is not None:
                        bb -= mean_b_i[ds:de]
                    K += ba @ bb.T
                    del bb
                del ba

        return K
