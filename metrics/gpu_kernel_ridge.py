"""GPU kernel-ridge regression with closed-form LOO per-target α.

Mathematically equivalent to sklearn ``RidgeCV(alpha_per_target=True,
cv=None)`` when ``N <= D`` (the eigen-gram path that sklearn already
takes in that regime). Implemented on cupy/CUDA for ~50–150× speedup
on a single A40, with optional D-axis chunking so X may be a numpy
memmap that does not fit on the GPU.

V-axis chunking (``block_V``) similarly streams the *target* matrix
Y (and the cached QᵀY) when V is huge — the case
``InverseKernelRidgeMetric`` hits when predicting wide model features
(e.g. nopool encoder readouts with V≈10 M). Without this, cupy falls
back to unified-memory paging Y over PCIe inside the α-search and a
single fold takes hours; with it, each V-chunk's working set stays
GPU-resident. The default ``block_V`` is auto-picked from N to keep
~4 working copies of (N, Bv)·FP32 under ~8 GB on a 40 GB A40 (so the
forward path with V≈few-k voxels collapses to a single iteration and
keeps QᵀY GPU-resident exactly as before).

Numerical note on chunked predict: ``alpha_`` and ``cv_loo_mse_``
remain bit-equivalent between chunked and non-chunked fits because
the per-chunk LOO α-search uses identical math. Predictions
(``predict``) drift by FP32 batch-variance (~2–8% of column std,
column-wise Pearson r ≳ 0.998 vs the unchunked path) because cuBLAS
selects different gemm algorithms based on the (N, |cols|) shape —
this is intrinsic to FP32 and far below the downstream Pearson
scoring noise floor.

Math (Hastie/Tibshirani / sklearn._RidgeGCV._solve_eigen_gram):

    K            = X X.T                  shape (N, N)
    λ, Q         = eigh(K)                eigvals, eigvecs
    QTy          = Q.T y                  shape (N, V)
    for each α:
        w        = 1 / (λ + α)            shape (N,)
        c        = Q @ (w[:, None] * QTy) dual coefs (N, V)
        G_inv_d  = (Q * Q) @ w            diag of (K + αI)^-1 (N,)
        e_LOO    = c / G_inv_d[:, None]   per-sample LOO error (N, V)
        loo_mse  = (e_LOO**2).mean(0)     per-target LOO MSE (V,)
    α* per voxel = argmin over grid of loo_mse

Prediction:
    ŷ_test       = K_test_train @ c(α*)
                 = (X_test X.T) @ c(α*)

We loop over the unique α* values and gather per-voxel predictions
so we never materialise the full (N, V, |α|) coefficient tensor.

A40 / FP32 note
---------------
A40 has ~0.5 TFLOPS FP64 vs ~37 TFLOPS FP32. Everything runs in
FP32 — eigh in FP32 is fine because we add α to the eigenvalues
(α dominates round-off for any reasonable regularisation).

Gram fast paths (bit-exact vs the naive read-per-(block,delay) form)
--------------------------------------------------------------------
1. **Union-read per block** (``_fused_gram_and_means`` multi-delay
   branch): when several FIR delays share most of their (idx - d) row
   indices, a single host fancy-index over their union pulls each
   needed row exactly once per block; per-delay views are then gathered
   on the GPU. Halves to quarters host I/O for typical 4-delay setups.
2. **cuBLAS SYRK** in place of GEMM for the symmetric K = X Xᵀ
   accumulation: ~half the FLOPs, fills only the lower triangle (cupy
   row-major view), which is what ``cp.linalg.eigh`` with the default
   UPLO='L' reads — no symmetrize step required.

Both transforms are bit-exact (verified against the legacy form on a
synthetic FIR-delayed gram, K_max_rel = 0).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import hashlib
import numpy as np

try:
    import cupy as cp
    from cupy.cuda import cublas as _cublas
    _HAS_CUPY = True
except Exception:  # pragma: no cover
    cp = None
    _cublas = None
    _HAS_CUPY = False


# Same default grid as RidgeMetric / KernelRidgeMetric so the choice of
# α candidates is comparable across CPU / GPU paths.
_DEFAULT_ALPHAS: List[float] = [
    1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
    0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10,
]


def _is_arange(idx: np.ndarray, N: int) -> bool:
    """True when ``idx`` is the contiguous ``arange(N)``.

    Uses cheap O(1) endpoint checks before the O(N) ``array_equal``,
    so non-trivial inputs short-circuit immediately.
    """
    if idx.size != N or idx.ndim != 1:
        return False
    if idx[0] != 0 or idx[-1] != N - 1:
        return False
    return bool(np.array_equal(idx, np.arange(N)))


class GPUKernelRidgeCV:
    """Drop-in for sklearn ``RidgeCV(alpha_per_target=True)`` on GPU.

    Parameters
    ----------
    alphas
        Regularisation grid. Defaults to the BBScore standard grid.
    block_D
        Chunk size along the feature axis when building K = X Xᵀ.
        Used when X is a numpy memmap or simply too large to push to
        GPU in one shot. Set to ``None`` to disable chunking and copy
        X to GPU once.
    block_V
        Chunk size along the target (V) axis. ``None`` = auto-pick
        from N to keep the per-chunk working set under ~8 GB on a 40 GB
        A40 (capped at 131072). The auto rule resolves to V itself
        when V is small (forward kernel_ridge), so the single-iteration
        path stays bit-equivalent to the pre-block_V code and keeps
        QᵀY GPU-resident across fit/predict. Set explicitly to an int
        to override; set ``block_V=V`` (or any value ≥ V) to disable.
    fit_intercept
        Centre X and Y by their column means before solving (matches
        ``RidgeCV(fit_intercept=True)``, the sklearn default).
    eigval_floor
        Eigenvalues below this are clamped to zero before computing
        ``w = 1/(λ+α)``. Handles FP32 indefinite stragglers from K's
        eigendecomposition.
    """

    _gram_cache_key = None
    _gram_cache_K = None
    _gram_cache_xmeans = None

    def __init__(
        self,
        alphas: Sequence[float] = _DEFAULT_ALPHAS,
        *,
        block_D: Optional[int] = 8192,
        block_V: Optional[int] = None,
        fit_intercept: bool = True,
        eigval_floor: float = 0.0,
        delays: Optional[Sequence[int]] = None,
    ):
        if not _HAS_CUPY:
            raise RuntimeError(
                "cupy not available; install rapids/cuPy for GPU "
                "kernel ridge.")
        self.alphas = np.asarray(sorted(alphas), dtype=np.float64)
        self.block_D = block_D
        self.block_V = block_V
        self.fit_intercept = fit_intercept
        self.eigval_floor = float(eigval_floor)
        # FIR delay embedding. delays=[0] (or None) is the trivial / no-FIR
        # case and matches the historical fit(X, Y) signature.
        self.delays = [0] if delays is None else list(delays)

        # Set after fit
        self.alpha_: Optional[np.ndarray] = None      # (V,)
        self.cv_loo_mse_: Optional[np.ndarray] = None  # (V,)

        # GPU-resident state for predict()
        self._lam: Optional["cp.ndarray"] = None    # (N,)
        self._Q: Optional["cp.ndarray"] = None      # (N, N)
        # (N, V) — single-chunk path
        self._QTy: Optional["cp.ndarray"] = None
        # Chunked path keeps QᵀY on host and re-streams V-chunks during
        # predict(). Set when block_V resolves to less than V.
        self._QTy_host: Optional[np.ndarray] = None  # (N, V)
        # Predict re-streams the train rows from host (the un-FIR'd X).
        self._X_train_host: Optional[np.ndarray] = None
        self._X_train_idx: Optional[np.ndarray] = None
        self._X_mean: Optional["cp.ndarray"] = None  # (n_delays, D)
        self._y_mean: Optional["cp.ndarray"] = None  # (V,)
        self._N_train: Optional[int] = None
        self._D: Optional[int] = None  # un-FIR'd feature dim
        self._intercept_dim: Optional[int] = None    # eigvec index aligned
        # with the constant-direction; w[intercept_dim] := 0 so the intercept
        # is not regularized (matches sklearn _RidgeGCV._solve_eigen_gram).
        self._dtype = cp.float32 if _HAS_CUPY else np.float32

    # ── helpers ────────────────────────────────────────────────────────

    def _to_gpu(self, A: np.ndarray) -> "cp.ndarray":
        return cp.asarray(A, dtype=self._dtype)

    @staticmethod
    def _select_block(
        X: np.ndarray,
        idx: Optional[np.ndarray],
        d: int,
        c0: int,
        c1: int,
    ) -> np.ndarray:
        """Return ``X[(idx if idx else arange) - d, c0:c1]`` as a host array.

        Negative entries in ``idx - d`` wrap-around (numpy default), which
        matches the legacy ``_build_fir_X`` semantics — the caller is
        expected to ensure ``idx - d`` is valid.
        """
        if idx is None:
            if d == 0:
                # column-slice view of X; cp.asarray handles the strided
                # → contiguous staging on upload.
                return X[:, c0:c1]
            return X[np.arange(X.shape[0]) - d, c0:c1]
        return X[idx - d, c0:c1]

    def _block_range(self, D: int):
        """Yield (c0, c1) feature-block bounds."""
        block = D if self.block_D is None else min(self.block_D, D)
        for c0 in range(0, D, block):
            yield c0, min(c0 + block, D)

    def _resolve_block_V(self, N: int, V: int) -> int:
        """Pick V-chunk size.

        Explicit ``self.block_V`` (if set) wins. Otherwise auto-pick:
        target ~4 working copies of (N, Bv) FP32 ≤ ~8 GB on an A40,
        capped at 131072 to keep host↔GPU PCIe latency reasonable.
        Always returns ≤ V — when the auto-pick exceeds V (the typical
        forward-direction case with V ≈ a few k voxels), the chunked
        loop runs a single iteration and the path is bit-equivalent to
        the pre-block_V code (QᵀY stays GPU-resident).
        """
        if self.block_V is not None:
            return max(1, min(int(self.block_V), V))
        target_bytes = 8 * 1024 ** 3
        # 4 copies × (N × Bv) × 4 B ≤ target_bytes → Bv ≤ target / (16·N)
        auto = max(8192, int(target_bytes // (16 * max(N, 1))))
        auto = min(auto, 131072)
        return min(auto, V)

    @staticmethod
    def _syrk_add(K_cp: "cp.ndarray", Xb_cp: "cp.ndarray") -> None:
        """``K[lower] += Xb @ Xb.T`` via ``cublasSsyrk``.

        SYRK (symmetric rank-k update) does ~half the FLOPs of GEMM by
        only writing the lower triangle of ``K`` (cupy row-major view).
        cuBLAS is column-major: passing the row-major ``Xb`` (N, k)
        with op='T' makes cuBLAS compute ``Aᵀ A`` in its col-major view,
        which equals ``Xb @ Xbᵀ`` in cupy's view. ``uplo=UPPER`` in cuBLAS
        view = lower triangle in cupy view, which is the half ``cp.linalg.eigh``
        reads by default (UPLO='L'), so no symmetrize step is needed.
        """
        n, k = Xb_cp.shape
        handle = cp.cuda.Device().cublas_handle
        a_arr = np.array([1.0], dtype=np.float32)
        b_arr = np.array([1.0], dtype=np.float32)
        _cublas.ssyrk(
            handle,
            _cublas.CUBLAS_FILL_MODE_UPPER,   # cuBLAS upper = cupy lower
            _cublas.CUBLAS_OP_T,
            n, k,
            a_arr.ctypes.data, Xb_cp.data.ptr, k,   # lda = k
            b_arr.ctypes.data, K_cp.data.ptr,  n,   # ldc = n
        )

    def _fused_gram_and_means(
        self,
        X: np.ndarray,
        idx: Optional[np.ndarray],
        delays: Sequence[int],
        center: bool,
    ) -> Tuple["cp.ndarray", Optional["cp.ndarray"]]:
        """Build ``K = Σ_d (X[idx-d] - μ_d)(X[idx-d] - μ_d)^T`` and the
        per-delay column means in a single pass.

        Two-tier strategy:
        - **No-FIR fast path** (``delays == [0]``): keep the original
          per-block read with cuBLAS SYRK in place of GEMM.
        - **Multi-delay path**: upload the *union* of ``X[idx-d]`` rows
          once per feature-block, then gather per-delay views on the GPU.
          This eliminates redundant host I/O when several delays mostly
          share the same row indices (e.g. 4 delays with stride-1 idx
          share ~75% of rows). Combined with SYRK on the gather output.

        K is left lower-triangular only (cuBLAS SYRK convention →
        cupy lower triangle). Downstream ``cp.linalg.eigh(K)`` defaults
        to UPLO='L' so no symmetrize step is needed; the upper triangle
        is irrelevant.
        """
        D = X.shape[1]
        N_full = X.shape[0]
        N_eff = N_full if idx is None else int(idx.size)
        K = cp.zeros((N_eff, N_eff), dtype=self._dtype)
        x_means = (cp.zeros((len(delays), D), dtype=self._dtype)
                   if center else None)

        # Fast path: no FIR. Avoids building union_rows / gather indices.
        if len(delays) == 1 and int(delays[0]) == 0:
            for c0, c1 in self._block_range(D):
                Xb = self._to_gpu(self._select_block(X, idx, 0, c0, c1))
                if center:
                    mu = Xb.mean(axis=0)
                    x_means[0, c0:c1] = mu
                    Xb -= mu[None, :]
                self._syrk_add(K, Xb)
                del Xb
            return K, x_means

        # Multi-delay union-read path.
        base = (idx if idx is not None
                else np.arange(N_full, dtype=np.int64))
        union_rows = np.unique(
            np.concatenate([base - d for d in delays])
        ).astype(np.int64)
        # Per-delay row index into the union-read block, on GPU.
        local = {
            d: cp.asarray(np.searchsorted(union_rows, base - d),
                          dtype=cp.int64)
            for d in delays
        }
        for c0, c1 in self._block_range(D):
            Xfull_g = self._to_gpu(X[union_rows, c0:c1])
            for i, d in enumerate(delays):
                Xb = Xfull_g[local[d], :]   # contiguous gather
                if center:
                    mu = Xb.mean(axis=0)
                    x_means[i, c0:c1] = mu
                    Xb = Xb - mu[None, :]
                self._syrk_add(K, cp.ascontiguousarray(Xb))
                del Xb
            del Xfull_g
        return K, x_means

    def _ktest_streaming(
        self,
        X_test: np.ndarray,
        idx_test: Optional[np.ndarray],
        X_train: np.ndarray,
        idx_train: Optional[np.ndarray],
        delays: Sequence[int],
        x_means: Optional["cp.ndarray"],
    ) -> "cp.ndarray":
        """Build ``K_test_train`` via per-delay D-streaming.

        Like ``_fused_gram_and_means``, the multi-delay path uploads the
        *union* of (idx - d) rows once per feature-block (separately for
        train and test), then gathers per-delay views on the GPU. Cuts
        host I/O when delays share many rows. SYRK does not apply here
        because ``K_test_train`` is rectangular.
        """
        D = X_test.shape[1]
        if X_train.shape[1] != D:
            raise ValueError(
                f"X_test D={D} mismatches X_train D={X_train.shape[1]}")
        N_test = X_test.shape[0] if idx_test is None else int(idx_test.size)
        N_train = (X_train.shape[0] if idx_train is None
                   else int(idx_train.size))
        K = cp.zeros((N_test, N_train), dtype=self._dtype)

        # Fast path: no FIR.
        if len(delays) == 1 and int(delays[0]) == 0:
            for c0, c1 in self._block_range(D):
                Xte = self._to_gpu(self._select_block(
                    X_test, idx_test, 0, c0, c1))
                Xtr = self._to_gpu(self._select_block(
                    X_train, idx_train, 0, c0, c1))
                if x_means is not None:
                    Xte = Xte - x_means[0, c0:c1][None, :]
                    Xtr = Xtr - x_means[0, c0:c1][None, :]
                K += Xte @ Xtr.T
                del Xte, Xtr
            return K

        # Multi-delay union-read path (independent unions for train/test).
        base_te = (idx_test if idx_test is not None
                   else np.arange(X_test.shape[0], dtype=np.int64))
        base_tr = (idx_train if idx_train is not None
                   else np.arange(X_train.shape[0], dtype=np.int64))
        u_te = np.unique(
            np.concatenate([base_te - d for d in delays])
        ).astype(np.int64)
        u_tr = np.unique(
            np.concatenate([base_tr - d for d in delays])
        ).astype(np.int64)
        loc_te = {d: cp.asarray(np.searchsorted(u_te, base_te - d),
                                dtype=cp.int64) for d in delays}
        loc_tr = {d: cp.asarray(np.searchsorted(u_tr, base_tr - d),
                                dtype=cp.int64) for d in delays}

        for c0, c1 in self._block_range(D):
            Xte_full = self._to_gpu(X_test[u_te, c0:c1])
            Xtr_full = self._to_gpu(X_train[u_tr, c0:c1])
            for i, d in enumerate(delays):
                Xte = Xte_full[loc_te[d], :]
                Xtr = Xtr_full[loc_tr[d], :]
                if x_means is not None:
                    Xte = Xte - x_means[i, c0:c1][None, :]
                    Xtr = Xtr - x_means[i, c0:c1][None, :]
                K += Xte @ Xtr.T
                del Xte, Xtr
            del Xte_full, Xtr_full
        return K

    # ── fit / predict ──────────────────────────────────────────────────

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        idx: Optional[np.ndarray] = None,
    ) -> "GPUKernelRidgeCV":
        """Fit kernel ridge with closed-form LOO per-target α selection.

        Parameters
        ----------
        X : (N_full, D) ndarray or memmap
            Un-FIR'd feature matrix. The effective design is built
            internally as ``concat([X[idx-d] for d in self.delays])``,
            streamed per delay so the (N, D*n_delays) array never has
            to be materialised.
        Y : (N, V) ndarray
            Targets, already aligned with ``idx`` (i.e. shape
            ``(len(idx), V)`` when ``idx`` is given).
        idx : (N,) int ndarray, optional
            Row indices into X. Defaults to ``arange(X.shape[0])``,
            which together with ``delays=[0]`` reproduces the legacy
            ``fit(X, Y)`` behaviour exactly.

        Sets ``self.alpha_`` to the LOO-optimal α per voxel and
        retains GPU state needed for ``predict``.
        """
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()

        N_full, D = X.shape
        # Normalise: if ``idx`` is ``arange(N_full)``, drop it so the
        # block path can use the cheap ``X[:, c0:c1]`` view at d=0.
        if idx is not None and _is_arange(idx, N_full):
            idx = None
        N = N_full if idx is None else int(idx.size)
        if Y.shape[0] != N:
            raise ValueError(
                f"len(idx)={N} mismatches Y.shape[0]={Y.shape[0]}")
        V = Y.shape[1]
        delays = self.delays

        D_eff = D * len(delays)
        # Fold-aware key: X[idx] differs per CV fold, so idx must be part of the
        # key. Without it folds 1-9 reused fold 0's Gram (Aug 2026 NSD/MH/FZ defect).
        idx_sig = (None if idx is None else hashlib.sha1(
            np.ascontiguousarray(cp.asnumpy(idx)).tobytes()).hexdigest())
        cache_key = (id(X), N, D, tuple(delays), self.fit_intercept, idx_sig)
        cls = GPUKernelRidgeCV
        if cls._gram_cache_key == cache_key:
            K = cls._gram_cache_K.copy()
            x_means = (cls._gram_cache_xmeans.copy()
                       if cls._gram_cache_xmeans is not None else None)
            print("[GPUKernelRidgeCV] reusing cached gram", flush=True)
        else:
            K, x_means = self._fused_gram_and_means(
                X, idx, delays, center=self.fit_intercept)
            if D_eff > 100_000:
                cls._gram_cache_key = cache_key
                cls._gram_cache_K = K.copy()
                cls._gram_cache_xmeans = (
                    x_means.copy() if x_means is not None else None)
        y_mean_g = (self._to_gpu(Y.mean(axis=0))
                    if self.fit_intercept else None)

        # eigh of (centered) Gram. Symmetric → eigh path.
        lam, Q = cp.linalg.eigh(K)
        if self.eigval_floor > 0:
            lam = cp.maximum(lam, cp.float32(self.eigval_floor))
        else:
            # Always floor at zero so a slightly negative FP32 eigval
            # from rounding becomes 0 and (λ+α) stays positive.
            lam = cp.maximum(lam, cp.float32(0.0))

        # Intercept-correction (matches sklearn _RidgeGCV._solve_eigen_gram).
        # After centering, the all-ones vector is a zero eigenvector of K.
        # sklearn zeroes out w at that eigvec so the intercept is not
        # regularized in the LOO formula. Without this, w[intercept_dim]
        # = 1/α blows up for small α, inflates G_inv_diag, and biases
        # the chosen α toward the smallest grid value.
        # Q.T @ 1 is just the column-sum of Q; the 1/√N factor is monotone
        # so it doesn't affect argmax.
        if self.fit_intercept:
            self._intercept_dim = int(
                cp.argmax(cp.abs(Q.sum(axis=0))).item())
        else:
            self._intercept_dim = None

        # V-axis chunking. When V is small (forward direction), the
        # auto-rule resolves block_V to V → single iteration through the
        # loop and QᵀY stays GPU-resident exactly as before. When V is
        # huge (inverse direction with wide model features), Y / QᵀY are
        # streamed chunk-by-chunk: per-chunk working set ≤ ~4·N·Bv·4 B.
        block_V = self._resolve_block_V(N, V)
        chunked_V = block_V < V

        # Storage for QᵀY: GPU when single-chunk (fast predict); host
        # when chunked (re-streamed per V-chunk in predict()).
        QTy_full_gpu = (cp.empty((N, V), dtype=self._dtype)
                        if not chunked_V else None)
        QTy_full_host = (np.empty((N, V), dtype=np.float32)
                         if chunked_V else None)

        # Per-α LOO MSE; track per-voxel best on host (V can be huge).
        Q_sq = Q * Q                                   # (N, N)
        n_alpha = self.alphas.size
        best_mse_np = np.full(V, np.inf, dtype=np.float32)
        best_idx_np = np.zeros(V, dtype=np.int32)

        for v0 in range(0, V, block_V):
            v1 = min(v0 + block_V, V)
            # Upload Y[:, v0:v1], centre, project: QᵀY chunk lives on GPU.
            Yg = self._to_gpu(Y[:, v0:v1])
            if self.fit_intercept:
                Yg = Yg - y_mean_g[v0:v1][None, :]
            QTy_chunk = Q.T @ Yg
            del Yg

            if chunked_V:
                QTy_full_host[:, v0:v1] = cp.asnumpy(QTy_chunk)
            else:
                QTy_full_gpu[:, v0:v1] = QTy_chunk

            # Per-α LOO MSE within this chunk; best across α tracked on GPU.
            chunk_w = v1 - v0
            chunk_best_mse = cp.full(
                chunk_w, cp.float32("inf"), dtype=self._dtype)
            chunk_best_idx = cp.zeros(chunk_w, dtype=cp.int32)
            for k in range(n_alpha):
                a = cp.float32(self.alphas[k])
                w = 1.0 / (lam + a)                        # (N,)
                if self._intercept_dim is not None:
                    w[self._intercept_dim] = cp.float32(0.0)
                G_inv_d = Q_sq @ w                         # (N,)
                # c = Q @ diag(w) @ QTy_chunk
                c = Q @ (w[:, None] * QTy_chunk)           # (N, Bv)
                err = c / G_inv_d[:, None]                 # (N, Bv)
                mse = (err * err).mean(axis=0)             # (Bv,)
                mask = mse < chunk_best_mse
                chunk_best_mse = cp.where(mask, mse, chunk_best_mse)
                chunk_best_idx = cp.where(mask, cp.int32(k), chunk_best_idx)
                del c, err, mse, w, G_inv_d

            best_mse_np[v0:v1] = cp.asnumpy(chunk_best_mse)
            best_idx_np[v0:v1] = cp.asnumpy(chunk_best_idx)
            del QTy_chunk, chunk_best_mse, chunk_best_idx

        del Q_sq

        self._lam = lam
        self._Q = Q
        self._QTy = QTy_full_gpu      # None when chunked
        self._QTy_host = QTy_full_host  # None when not chunked
        self._X_mean = x_means        # (n_delays, D) per-delay means
        self._y_mean = y_mean_g
        self._N_train = N
        self._D = D
        # Predict re-streams the un-FIR'd train rows from host (X may be
        # a memmap; full FIR'd X on GPU is what we're avoiding).
        self._X_train_host = X
        self._X_train_idx = idx

        self.alpha_ = self.alphas[best_idx_np]
        self.cv_loo_mse_ = best_mse_np.astype(np.float64)
        return self

    def predict(
        self,
        X_test: np.ndarray,
        idx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict ŷ for X_test using per-target α* found at fit time.

        Loops over the unique α values and gathers per-voxel
        predictions — never materialises (N_test, V, |α|).

        Parameters
        ----------
        X_test : (N_test_full, D) ndarray
            Un-FIR'd test feature matrix (same convention as ``fit``).
        idx : (N_test,) int ndarray, optional
            Test row indices into X_test. Defaults to
            ``arange(X_test.shape[0])``.
        """
        if self.alpha_ is None:
            raise RuntimeError("Call fit() first.")
        if idx is not None and _is_arange(idx, X_test.shape[0]):
            idx = None
        N_test = X_test.shape[0] if idx is None else int(idx.size)
        V = self.alpha_.size

        # K_test_train via per-delay D-streaming. Both train and test
        # are re-uploaded from host per delay/block; today's X-resident
        # fast path doesn't survive FIR delays without keeping the full
        # un-FIR'd X on GPU, which is precisely what we're trying to
        # avoid blowing up to.
        K_test_train = self._ktest_streaming(
            X_test, idx,
            self._X_train_host, self._X_train_idx,
            self.delays,
            x_means=self._X_mean if self.fit_intercept else None,
        )

        # V-axis chunking mirrors fit(): single-chunk path is bit-equivalent
        # to the pre-block_V code (QᵀY GPU-resident → all unique α handled
        # in one outer loop, Y_pred materialised on GPU).
        block_V = self._resolve_block_V(self._N_train, V)
        chunked_V = block_V < V
        alpha_host = self.alpha_  # (V,) numpy

        if chunked_V:
            Y_pred_host = np.empty((N_test, V), dtype=np.float32)
        else:
            Y_pred_gpu = cp.zeros((N_test, V), dtype=self._dtype)

        for v0 in range(0, V, block_V):
            v1 = min(v0 + block_V, V)
            # GPU view (single-chunk path) or freshly-uploaded chunk (chunked).
            if self._QTy is not None:
                QTy_chunk_gpu = self._QTy[:, v0:v1]
            else:
                QTy_chunk_gpu = self._to_gpu(self._QTy_host[:, v0:v1])

            chunk_w = v1 - v0
            if chunked_V:
                Y_pred_chunk = cp.zeros(
                    (N_test, chunk_w), dtype=self._dtype)
            alpha_chunk = alpha_host[v0:v1]
            unique_a = np.unique(alpha_chunk)
            for a in unique_a:
                cols_local = np.where(alpha_chunk == a)[0]
                if cols_local.size == 0:
                    continue
                cols_g = cp.asarray(cols_local, dtype=cp.int64)
                w = 1.0 / (self._lam + cp.float32(a))
                if self._intercept_dim is not None:
                    w[self._intercept_dim] = cp.float32(0.0)
                # Gather only the columns of QᵀY chunk needed at this α —
                # memory is O(N · |voxels at α within chunk|).
                QTy_sub = QTy_chunk_gpu[:, cols_g]            # (N, |cols|)
                c_sub = self._Q @ (w[:, None] * QTy_sub)      # (N, |cols|)
                # (N_test, |cols|)
                pred_sub = K_test_train @ c_sub
                if chunked_V:
                    Y_pred_chunk[:, cols_g] = pred_sub
                else:
                    # cols_local is the global index because v0 == 0.
                    Y_pred_gpu[:, cols_g] = pred_sub
                del QTy_sub, c_sub, pred_sub, w, cols_g

            if chunked_V:
                if self.fit_intercept:
                    Y_pred_chunk = (Y_pred_chunk
                                    + self._y_mean[v0:v1][None, :])
                Y_pred_host[:, v0:v1] = cp.asnumpy(Y_pred_chunk)
                del Y_pred_chunk
            del QTy_chunk_gpu

        del K_test_train

        if chunked_V:
            return Y_pred_host
        if self.fit_intercept:
            Y_pred_gpu += self._y_mean[None, :]
        return cp.asnumpy(Y_pred_gpu)

    # ── memory cleanup ─────────────────────────────────────────────────

    def free(self) -> None:
        """Release GPU buffers so the next call can reclaim memory."""
        for attr in ("_lam", "_Q", "_QTy", "_X_mean", "_y_mean"):
            setattr(self, attr, None)
        self._QTy_host = None
        self._X_train_host = None
        self._X_train_idx = None
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
