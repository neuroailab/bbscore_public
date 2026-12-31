"""
Kernel ridge regression with FIR temporal delay embedding.

Solves the scalability problem for brain encoding benchmarks where both
the number of samples (TRs, ~100k+) and the feature dimension (model
units, ~100k+) are too large for standard ridge regression.

Standard ridge fails at this scale because:
  - Primal solver needs X'X : (D x D) ~ (100k x 100k) = 40+ GB
  - Dual solver needs XX'  : (N x N) ~ (100k x 100k) = 40+ GB

Strategy — two complementary ideas that make the problem tractable:

1. **FIR delay embedding**.  For each TR, concatenate features from
   several preceding TRs.  This lets ridge learn the hemodynamic
   response shape per voxel from data (rather than assuming a fixed
   delay), typically improving encoding R² by 5-15 %.  It also
   captures temporal context — important for audio / language models
   whose per-frame features may not encode preceding context the way
   the brain integrates it through the sluggish BOLD response.

2. **Temporal subsampling**.  Keep every k-th TR (default: k = number
   of FIR delays).  Adjacent TRs in fMRI are heavily autocorrelated
   (HRF FWHM ≈ 5 s vs TR ≈ 1.5 s), so dropping them barely changes
   the ridge fit.  Critically, when k equals the number of delays
   every original TR's features still appear in exactly one training
   sample — it is a *partition* of the time axis, not lossy
   compression.

After subsampling, N_sub ≈ 30 k < D ≈ 100 k+, so we can solve in the
dual / kernel space.  The kernel K = X X' is computed incrementally
(one delay block at a time) to keep peak memory bounded at roughly
one delay block + the kernel matrix.

The solution is mathematically exact ridge regression — no random
projections, no PCA, no approximation on the feature side.

Works with all modalities (image, video, audio, language).  The FIR
delays model the *brain's* hemodynamic temporal integration, which is
a property of the fMRI measurement, not the stimulus modality.

Example usage
-------------
>>> metric = KernelRidgeMetric(
...     delays=[0, 1, 2, 3],   # 4 FIR taps ≈ 6 s HRF window
...     subsample_rate=4,       # keep every 4th TR → zero-loss partition
... )
>>> scores = metric.compute(
...     source=features_train,   # (N_train, D)
...     target=bold_train,       # (N_train, V)
...     test_source=features_test,
...     test_target=bold_test,
... )
"""
from __future__ import annotations

from typing import Dict, List, Optional, Union

import numpy as np
from sklearn.metrics import r2_score
from tqdm import tqdm

from .base import BaseMetric
from .utils import pearson_correlation_scorer


# ── Default regularisation grid (same as RidgeMetric) ──────────────
_DEFAULT_ALPHAS: List[float] = [
    1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
    0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10,
]


class KernelRidgeMetric(BaseMetric):
    """Kernel (dual) ridge with FIR delay embedding and TR subsampling.

    Parameters
    ----------
    delays : list of int
        FIR tap indices.  ``[0, 1, 2, 3]`` means each training sample
        at TR *t* uses features from TRs *t, t-1, t-2, t-3*.
    subsample_rate : int or None
        Keep every k-th TR for training.  ``None`` defaults to
        ``len(delays)`` (zero-loss partition).  Set to 1 to disable.
    alpha_options : list of float
        Regularisation candidates for alpha search.
    alpha_subsample_voxels : int
        Number of target voxels subsampled for fast alpha selection.
    val_fraction : float
        Fraction of (subsampled) training TRs held out for alpha
        selection.
    ceiling : array-like or None
        Per-voxel ceiling for score normalisation.
    """

    def __init__(
        self,
        delays: List[int] = [0],
        subsample_rate: Optional[int] = None,
        alpha_options: List[float] = _DEFAULT_ALPHAS,
        val_fraction: float = 0.1,
        ceiling: Optional[np.ndarray] = None,
        backend: str = "cpu",
    ):
        # Default = no FIR embedding (delays=[0]); single-trial benchmarks
        # (NSD, TVSD, THINGS-fMRI) have no within-sample HRF structure.
        # Algonauts2025 passes delays=[0,1,2,3] explicitly for TR-by-TR
        # fMRI where the HRF spans several TRs.
        super().__init__(ceiling)
        self.delays = sorted(delays)
        self.max_delay = max(delays) if delays else 0
        self.subsample_rate = (
            subsample_rate if subsample_rate is not None else len(delays)
        )
        self.alpha_options = alpha_options
        self.val_fraction = val_fraction
        if backend not in ("cpu", "gpu"):
            raise ValueError(
                f"backend must be 'cpu' or 'gpu'; got {backend!r}")
        self.backend = backend

    # ── FIR helpers ────────────────────────────────────────────────

    def _kept_indices(self, N: int, subsample: bool) -> np.ndarray:
        """Return the TR indices that survive delay trimming (+ optional
        subsampling)."""
        start = self.max_delay
        if subsample and self.subsample_rate > 1:
            return np.arange(start, N, self.subsample_rate)
        return np.arange(start, N)

    def _fir_means(
        self, X: np.ndarray, idx: np.ndarray,
    ) -> np.ndarray:
        """Per-delay feature mean at ``idx``, returned as a list of
        length ``n_delays``, each of shape ``(D,)``."""
        return [X[idx - d].mean(axis=0).astype(np.float64)
                for d in self.delays]

    def _kernel_incremental(
        self,
        X_a: np.ndarray, idx_a: np.ndarray,
        X_b: Optional[np.ndarray] = None,
        idx_b: Optional[np.ndarray] = None,
        means_a: Optional[list] = None,
        means_b: Optional[list] = None,
    ) -> np.ndarray:
        """Compute K = FIR(X_a)[idx_a] @ FIR(X_b)[idx_b].T

        Accumulated one delay block at a time so only one (N, D)
        slice is in memory at once.  If ``means_a`` / ``means_b`` are
        given the blocks are centred (intercept support).

        If X_b / idx_b are None, computes K_aa (symmetric).
        """
        symmetric = X_b is None
        if symmetric:
            X_b, idx_b, means_b = X_a, idx_a, means_a

        Na, Nb = len(idx_a), len(idx_b)
        K = np.zeros((Na, Nb), dtype=np.float64)

        for i, d in enumerate(self.delays):
            ba = X_a[idx_a - d].astype(np.float64)
            if means_a is not None:
                ba -= means_a[i]

            if symmetric:
                K += ba @ ba.T
            else:
                bb = X_b[idx_b - d].astype(np.float64)
                if means_b is not None:
                    bb -= means_b[i]
                K += ba @ bb.T
                del bb
            del ba

        return K

    # ── Alpha selection ────────────────────────────────────────────

    def _select_alpha(
        self,
        K_full: np.ndarray,
        y_full: np.ndarray,
    ) -> np.ndarray:
        """Per-voxel alpha on a held-out validation slice.

        Eigendecomposes K_tr once, then scores every (alpha, voxel)
        pair in the eig basis. Each voxel gets the alpha that maximises
        its Pearson r on the validation split. No voxel subsampling.

        Returns
        -------
        np.ndarray, shape (V,)
            Per-voxel best alpha.
        """
        V = y_full.shape[1]
        rng = np.random.RandomState(42)

        N = K_full.shape[0]
        N_val = max(int(N * self.val_fraction), 1)
        perm = rng.permutation(N)
        val_idx, tr_idx = perm[:N_val], perm[N_val:]

        K_tr = K_full[np.ix_(tr_idx, tr_idx)]
        K_vt = K_full[np.ix_(val_idx, tr_idx)]

        # One-shot symmetric eigendecomp of K_tr
        eigvals, U = np.linalg.eigh(K_tr)
        eigvals = np.maximum(eigvals, 0.0)  # floor tiny negatives

        y_tr = y_full[tr_idx].astype(np.float64)
        y_vl = y_full[val_idx].astype(np.float64)

        # Precompute once; the per-alpha loop is then a single gemm.
        c_tilde = U.T @ y_tr          # (N_tr, V)
        K_vt_tilde = K_vt @ U         # (N_val, N_tr)

        y_vl_c = y_vl - y_vl.mean(axis=0, keepdims=True)
        y_vl_ss = (y_vl_c ** 2).sum(axis=0)

        best_r = np.full(V, -np.inf, dtype=np.float64)
        best_alpha = np.full(V, self.alpha_options[0], dtype=np.float64)

        for alpha in self.alpha_options:
            scales = 1.0 / (eigvals + alpha)
            preds = K_vt_tilde @ (scales[:, None] * c_tilde)
            preds_c = preds - preds.mean(axis=0, keepdims=True)
            num = (y_vl_c * preds_c).sum(axis=0)
            den = np.sqrt(y_vl_ss * (preds_c ** 2).sum(axis=0) + 1e-30)
            r = np.where(den > 0, num / den, -np.inf)
            better = r > best_r
            best_r = np.where(better, r, best_r)
            best_alpha = np.where(better, alpha, best_alpha)

        return best_alpha

    # ── Solve + predict ────────────────────────────────────────────

    def _solve_and_predict(
        self,
        K_train: np.ndarray,
        y_train: np.ndarray,
        K_test: np.ndarray,
        alpha,
        y_mean: Optional[np.ndarray] = None,
        chunk_size: int = 4000,
    ) -> np.ndarray:
        """Solve (K + αI) c = y_centered and predict K_test @ c via eigh.

        K = U Λ Uᵀ, then (K + αI)⁻¹ = U diag(1/(λ + α)) Uᵀ. We compute
        Y~ = Uᵀy and M = K_test U once, then per-α prediction is a
        diagonal scaling and one gemm. Eigenvalues are floored at 0 so
        the rounding-error indefiniteness that builds up when summing
        large D-axis kernels is handled exactly: those modes contribute
        zero regardless of α (no jitter perturbation of the answer).
        Per-voxel α is handled by grouping voxels by their chosen α.
        Uses the same eigen path as `_select_alpha`, so the α picked
        on the validation slice is the α actually solved with at test.
        """
        N_tr = K_train.shape[0]
        N_te = K_test.shape[0]
        V = y_train.shape[1]

        alpha_arr = np.atleast_1d(np.asarray(alpha, dtype=np.float64))
        if alpha_arr.size == 1:
            alpha_arr = np.full(V, alpha_arr.item())
        if alpha_arr.shape != (V,):
            raise ValueError(
                f"alpha shape {alpha_arr.shape} incompatible with V={V}")

        eigvals, U = np.linalg.eigh(K_train)
        eigvals = np.maximum(eigvals, 0.0)

        Y_tilde = U.T @ y_train.astype(np.float64, copy=False)
        M = K_test @ U
        del U

        preds = np.empty((N_te, V), dtype=np.float32)
        for a in np.unique(alpha_arr):
            cols = np.flatnonzero(alpha_arr == a)
            scales = 1.0 / (eigvals + a)
            for s in range(0, cols.size, chunk_size):
                idx = cols[s:s + chunk_size]
                Y_block = scales[:, None] * Y_tilde[:, idx]
                p = (M @ Y_block).astype(np.float32)
                if y_mean is not None:
                    p += y_mean[idx].astype(np.float32)
                preds[:, idx] = p

        return preds

    # ── Scoring ────────────────────────────────────────────────────

    @staticmethod
    def _score(
        y_true: np.ndarray, y_pred: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        V = y_true.shape[1]
        pearson = np.array([
            pearson_correlation_scorer(y_true[:, i], y_pred[:, i])
            for i in range(V)
        ])
        r2 = np.array([
            r2_score(y_true[:, i], y_pred[:, i])
            for i in range(V)
        ])
        return {"pearson": pearson, "r2": r2}

    @staticmethod
    def _score_vectorized(
        y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8,
    ) -> Dict[str, np.ndarray]:
        """Vectorised per-column equivalent of ``_score``.

        Matches the python-loop ``_score`` to FP64 noise but runs in
        bulk numpy, ~1000× faster for wide V. The Pearson path mirrors
        ``utils.pearson_correlation_scorer`` (Fisher-like transform
        ``(2r)/(1+r)`` with zero-variance fallbacks); the R² path
        mirrors ``sklearn.metrics.r2_score`` per column.
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        N = y_true.shape[0]

        yt_mean = y_true.mean(axis=0, keepdims=True)
        yp_mean = y_pred.mean(axis=0, keepdims=True)
        yt_c = y_true - yt_mean
        yp_c = y_pred - yp_mean

        var_true = (yt_c * yt_c).sum(axis=0) / N
        var_pred = (yp_c * yp_c).sum(axis=0) / N
        bad = (var_true < eps) | (var_pred < eps)

        num = (yt_c * yp_c).sum(axis=0)
        den = np.sqrt((yt_c * yt_c).sum(axis=0)) * \
            np.sqrt((yp_c * yp_c).sum(axis=0))
        r = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)

        if bad.any():
            col_diff = np.abs(y_true - y_pred).max(axis=0)
            match = col_diff <= eps
            r = np.where(bad, np.where(match, 1.0, 0.0), r)

        pearson = np.where(r != 1.0, (2.0 * r) / (1.0 + r), 1.0)

        ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
        ss_tot = (yt_c * yt_c).sum(axis=0)
        r2 = np.where(
            ss_tot > 0,
            1.0 - ss_res / np.maximum(ss_tot, 1e-300),
            np.where(ss_res > 0, 0.0, 1.0),
        )
        return {"pearson": pearson, "r2": r2}

    # ── Public interface ───────────────────────────────────────────

    def fit_predict(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: np.ndarray,
    ) -> tuple:
        """Fit kernel ridge on (source, target) and predict on test_source.

        Returns
        -------
        preds : np.ndarray, shape (len(test_idx), V)
            Predictions for the kept test TRs.
        test_idx : np.ndarray
            Indices into test_source that were scored (first max_delay
            TRs are dropped because they lack FIR context).
        best_alpha : np.ndarray, shape (V,)
            Per-voxel regularisation strength selected on a held-out slice.
        """
        if source.ndim > 2:
            source = source.reshape(source.shape[0], -1)
        if test_source.ndim > 2:
            test_source = test_source.reshape(test_source.shape[0], -1)

        train_idx = self._kept_indices(source.shape[0], subsample=True)
        test_idx = self._kept_indices(test_source.shape[0], subsample=False)

        if self.backend == "gpu":
            return self._fit_predict_gpu(
                source, target, test_source, train_idx, test_idx)

        N_tr, N_te = len(train_idx), len(test_idx)
        D = source.shape[1]
        n_delays = len(self.delays)
        print(
            f"[KernelRidge] N_train={source.shape[0]} -> {N_tr} "
            f"(subsample {self.subsample_rate}x), "
            f"N_test={test_source.shape[0]} -> {N_te}, "
            f"D={D}, FIR delays={self.delays}, "
            f"effective D={D * n_delays}"
        )

        train_means = self._fir_means(source, train_idx)
        y_train_raw = target[train_idx]
        y_mean = y_train_raw.mean(axis=0).astype(np.float64)
        y_train = (y_train_raw - y_mean).astype(np.float64)

        print("[KernelRidge] computing train kernel ...")
        K_train = self._kernel_incremental(
            source, train_idx, means_a=train_means)

        print("[KernelRidge] selecting alpha ...")
        best_alpha = self._select_alpha(K_train, y_train)
        u, c = np.unique(best_alpha, return_counts=True)
        print("[KernelRidge] per-voxel alpha: " +
              ", ".join(f"{a:.0e}:{ct}" for a, ct in zip(u, c)))

        print("[KernelRidge] computing test kernel ...")
        K_test = self._kernel_incremental(
            test_source, test_idx, source, train_idx,
            means_a=train_means, means_b=train_means)

        print("[KernelRidge] solving + predicting ...")
        preds = self._solve_and_predict(
            K_train, y_train, K_test, best_alpha, y_mean=y_mean)

        return preds, test_idx, best_alpha

    def _fit_predict_gpu(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: np.ndarray,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
    ) -> tuple:
        """GPU streaming counterpart to ``fit_predict``.

        Hands the un-FIR'd source/test_source straight to
        ``GPUKernelRidgeCV`` along with ``delays`` and the kept indices.
        The (N, D*n_delays) FIR'd X is never materialised; the gram is
        built by streaming D-blocks across delays inside the GPU
        backend (cf. ``metrics.gpu_kernel_ridge``).
        """
        from .gpu_kernel_ridge import GPUKernelRidgeCV
        import time

        N_tr, N_te = len(train_idx), len(test_idx)
        D = source.shape[1]
        n_delays = len(self.delays)
        D_eff = D * n_delays
        print(
            f"[GPUKernelRidge] N_train={source.shape[0]} -> {N_tr} "
            f"(subsample {self.subsample_rate}x), "
            f"N_test={test_source.shape[0]} -> {N_te}, "
            f"D={D}, FIR delays={self.delays}, D_eff={D_eff}",
            flush=True,
        )

        # Cast once; no FIR materialisation. Streaming happens on GPU.
        if source.dtype != np.float32:
            source = source.astype(np.float32, copy=False)
        if test_source.dtype != np.float32:
            test_source = test_source.astype(np.float32, copy=False)
        y_train = target[train_idx]

        t0 = time.time()
        block_D = 8192 if D_eff > 8192 else None
        gpu = GPUKernelRidgeCV(
            alphas=self.alpha_options,
            block_D=block_D,
            fit_intercept=True,
            delays=self.delays,
        )
        gpu.fit(source, y_train, idx=train_idx)
        print(f"[GPUKernelRidge] fit done in "
              f"{time.time() - t0:.1f}s", flush=True)
        u, c = np.unique(gpu.alpha_, return_counts=True)
        print("[GPUKernelRidge] per-voxel alpha: " +
              ", ".join(f"{a:.0e}:{ct}" for a, ct in zip(u, c)),
              flush=True)

        t0 = time.time()
        preds = gpu.predict(test_source, idx=test_idx)
        print(f"[GPUKernelRidge] predict done in "
              f"{time.time() - t0:.1f}s", flush=True)

        best_alpha = np.asarray(gpu.alpha_).copy()
        gpu.free()
        return preds, test_idx, best_alpha

    # ── FIR'd X assembly (used by the GPU backend) ─────────────────

    def _build_fir_X(
        self,
        X: np.ndarray,
        idx: np.ndarray,
        dtype: np.dtype = np.float32,
    ) -> np.ndarray:
        """Concatenate X[idx - d] for d in self.delays along the
        feature axis, producing a (len(idx), D * n_delays) array.

        This is the explicit form of the FIR delay embedding the
        CPU path builds incrementally inside ``_kernel_incremental``;
        materialising it lets us hand off to a downstream solver
        (e.g. ``GPUKernelRidgeCV``) without re-implementing the
        delay-aware kernel build on GPU.
        """
        # Trivial case (delays=[0], idx is the full arange, dtype matches):
        # the embedding is the identity, so skip the 2× full-array copy.
        # THINGS-fMRI hits this path; on a 9 GB X it saves ~18 GB of memory
        # traffic per call, which is the dominant cost under multi-chain
        # CPU/RAM contention.
        if (len(self.delays) == 1 and self.delays[0] == 0
                and X.dtype == dtype
                and idx.ndim == 1 and idx.size == X.shape[0]
                and idx[0] == 0 and idx[-1] == X.shape[0] - 1
                and np.array_equal(idx, np.arange(X.shape[0]))):
            return X
        D = X.shape[1]
        n_delays = len(self.delays)
        out = np.empty((len(idx), D * n_delays), dtype=dtype)
        for i, d in enumerate(self.delays):
            out[:, i * D:(i + 1) * D] = X[idx - d].astype(dtype, copy=False)
        return out

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:

        if source.ndim > 2:
            source = source.reshape(source.shape[0], -1)
        if test_source is not None and test_source.ndim > 2:
            test_source = test_source.reshape(test_source.shape[0], -1)

        if self.backend == "gpu":
            return self._compute_raw_gpu(
                source, target, test_source, test_target, stratify_on)

        # --- Predefined train/test split ---
        if test_source is not None:
            train_idx = self._kept_indices(source.shape[0], subsample=True)
            test_idx = self._kept_indices(test_source.shape[0],
                                          subsample=False)

            N_tr, N_te = len(train_idx), len(test_idx)
            D = source.shape[1]
            n_delays = len(self.delays)
            print(
                f"[KernelRidge] N_train={source.shape[0]} -> {N_tr} "
                f"(subsample {self.subsample_rate}x), "
                f"N_test={test_source.shape[0]} -> {N_te}, "
                f"D={D}, FIR delays={self.delays}, "
                f"effective D={D * n_delays}"
            )

            # Centering (intercept) — compute means on TRAIN split
            train_means = self._fir_means(source, train_idx)
            y_train_raw = target[train_idx]
            y_mean = y_train_raw.mean(axis=0).astype(np.float64)
            y_train = (y_train_raw - y_mean).astype(np.float64)
            y_test = test_target[test_idx]

            import time
            t0 = time.time()
            print(f"[KernelRidge] computing train kernel ...", flush=True)
            K_train = self._kernel_incremental(
                source, train_idx, means_a=train_means)
            print(f"[KernelRidge] train kernel done in "
                  f"{time.time() - t0:.1f}s", flush=True)

            t0 = time.time()
            print("[KernelRidge] selecting alpha ...", flush=True)
            best_alpha = self._select_alpha(K_train, y_train)
            u, c = np.unique(best_alpha, return_counts=True)
            print("[KernelRidge] per-voxel alpha: " +
                  ", ".join(f"{a:.0e}:{ct}" for a, ct in zip(u, c)) +
                  f" (selected in {time.time() - t0:.1f}s)", flush=True)

            t0 = time.time()
            print("[KernelRidge] computing test kernel ...", flush=True)
            K_test = self._kernel_incremental(
                test_source, test_idx, source, train_idx,
                means_a=train_means, means_b=train_means)
            print(f"[KernelRidge] test kernel done in "
                  f"{time.time() - t0:.1f}s", flush=True)

            t0 = time.time()
            print("[KernelRidge] solving + predicting ...", flush=True)
            preds = self._solve_and_predict(
                K_train, y_train, K_test, best_alpha, y_mean=y_mean)
            print(f"[KernelRidge] solve+predict done in "
                  f"{time.time() - t0:.1f}s", flush=True)

            scores = self._score(y_test, preds)
            return {k: np.array([v]) for k, v in scores.items()}

        # --- K-fold CV (no predefined test set) ---
        from sklearn.model_selection import KFold

        all_idx = self._kept_indices(source.shape[0], subsample=True)
        print(
            f"[KernelRidge] K-fold CV: N={source.shape[0]} -> "
            f"{len(all_idx)} (subsample {self.subsample_rate}x), "
            f"D={source.shape[1]}, FIR delays={self.delays}"
        )

        # Compute centred kernel on all kept TRs
        all_means = self._fir_means(source, all_idx)
        y_all_raw = target[all_idx]
        y_global_mean = y_all_raw.mean(axis=0).astype(np.float64)
        y_all = (y_all_raw - y_global_mean).astype(np.float64)

        print("[KernelRidge] computing full kernel ...")
        K_all = self._kernel_incremental(
            source, all_idx, means_a=all_means)

        kf = KFold(n_splits=10, shuffle=True, random_state=42)
        fold_scores = {name: [] for name in ["pearson", "r2"]}

        for fold_tr, fold_val in tqdm(
            kf.split(all_idx), total=10, desc="KernelRidge folds"
        ):
            K_tr = K_all[np.ix_(fold_tr, fold_tr)]
            K_vl = K_all[np.ix_(fold_val, fold_tr)]
            y_tr = y_all[fold_tr]
            y_vl_raw = y_all_raw[fold_val]

            # Re-centre on fold train (for a proper intercept per fold)
            fold_mean = y_all_raw[fold_tr].mean(axis=0).astype(np.float64)
            y_tr_c = (y_all_raw[fold_tr] - fold_mean).astype(np.float64)

            alpha = self._select_alpha(K_tr, y_tr_c)
            preds = self._solve_and_predict(
                K_tr, y_tr_c, K_vl, alpha, y_mean=fold_mean)
            sc = self._score(y_vl_raw, preds)
            for name in fold_scores:
                fold_scores[name].append(sc[name])

        return {k: np.array(v) for k, v in fold_scores.items()}

    # ── GPU backend ────────────────────────────────────────────────

    def _compute_raw_gpu(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """GPU kernel-ridge with closed-form LOO per-target α.

        Mirrors the CPU path. ``GPUKernelRidgeCV`` builds the Gram by
        streaming D in blocks across delays — the (N, D*n_delays) FIR'd
        array is never materialised. It then eigh's K, picks α per voxel
        by LOO, and predicts on the held-out test set.

        Numerically equivalent to the materialised-FIR + eigh path:
        K agrees to ~1e-6 relative (FP32 noise); ŷ agrees to ~3e-6 abs.
        """
        from .gpu_kernel_ridge import GPUKernelRidgeCV
        import time

        if test_source is None:
            return self._compute_raw_gpu_kfold(source, target)

        train_idx = self._kept_indices(source.shape[0], subsample=True)
        test_idx = self._kept_indices(test_source.shape[0],
                                      subsample=False)

        D = source.shape[1]
        n_delays = len(self.delays)
        D_eff = D * n_delays
        print(
            f"[GPUKernelRidge] N_train={source.shape[0]} -> "
            f"{len(train_idx)} (subsample {self.subsample_rate}x), "
            f"N_test={test_source.shape[0]} -> {len(test_idx)}, "
            f"D={D}, FIR delays={self.delays}, D_eff={D_eff}",
            flush=True,
        )

        # Cast source / test_source to float32 once, no FIR materialisation:
        # GPUKernelRidgeCV builds K (and K_test_train) by streaming D in
        # blocks across delays, so the (N, D*n_delays) array never exists.
        if source.dtype != np.float32:
            source = source.astype(np.float32, copy=False)
        if test_source.dtype != np.float32:
            test_source = test_source.astype(np.float32, copy=False)
        y_train = target[train_idx]
        y_test = test_target[test_idx]

        t0 = time.time()
        # block_D auto: chunk D-axis if effective D large
        block_D = 8192 if D_eff > 8192 else None
        gpu = GPUKernelRidgeCV(
            alphas=self.alpha_options,
            block_D=block_D,
            fit_intercept=True,
            delays=self.delays,
        )
        gpu.fit(source, y_train, idx=train_idx)
        print(f"[GPUKernelRidge] fit done in "
              f"{time.time() - t0:.1f}s", flush=True)
        u, c = np.unique(gpu.alpha_, return_counts=True)
        print("[GPUKernelRidge] per-voxel α: " +
              ", ".join(f"{a:.0e}:{ct}" for a, ct in zip(u, c)),
              flush=True)

        t0 = time.time()
        preds = gpu.predict(test_source, idx=test_idx)
        print(f"[GPUKernelRidge] predict done in "
              f"{time.time() - t0:.1f}s", flush=True)
        gpu.free()

        scores = self._score(y_test, preds)
        return {k: np.array([v]) for k, v in scores.items()}

    def _compute_raw_gpu_kfold(
        self,
        source: np.ndarray,
        target: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """GPU 10-fold CV (mirrors the CPU K-fold branch).

        Used when ``test_source`` is None (e.g. NSDShared benchmarks
        where all 1000 stimuli serve as both train and val via K-fold).
        Each fold instantiates a fresh ``GPUKernelRidgeCV`` so block_V
        scales with the per-fold N — for inverse direction with V
        ≫ N, the chunked α-search keeps the per-chunk working set on
        GPU and avoids unified-memory paging.
        """
        from sklearn.model_selection import KFold
        from .gpu_kernel_ridge import GPUKernelRidgeCV
        import time

        all_idx = self._kept_indices(source.shape[0], subsample=True)
        D = source.shape[1]
        n_delays = len(self.delays)
        D_eff = D * n_delays
        print(
            f"[GPUKernelRidge] K-fold CV: N={source.shape[0]} -> "
            f"{len(all_idx)} (subsample {self.subsample_rate}x), "
            f"D={D}, FIR delays={self.delays}, D_eff={D_eff}",
            flush=True,
        )

        if source.dtype != np.float32:
            source = source.astype(np.float32, copy=False)

        block_D = 8192 if D_eff > 8192 else None

        kf = KFold(n_splits=10, shuffle=True, random_state=42)
        fold_scores = {name: [] for name in ["pearson", "r2"]}

        for fold_tr, fold_val in tqdm(
            kf.split(all_idx), total=10, desc="GPUKernelRidge folds"
        ):
            train_idx = all_idx[fold_tr]
            val_idx = all_idx[fold_val]
            y_train = target[train_idx]
            y_val = target[val_idx]

            t0 = time.time()
            gpu = GPUKernelRidgeCV(
                alphas=self.alpha_options,
                block_D=block_D,
                fit_intercept=True,
                delays=self.delays,
            )
            gpu.fit(source, y_train, idx=train_idx)
            preds = gpu.predict(source, idx=val_idx)
            gpu.free()

            # Vectorised _score: python-loop r2/pearson over V=10 M
            # alone is ~30 min/fold; the vectorised path is ~5 s.
            sc = self._score_vectorized(y_val, preds)
            for name in fold_scores:
                fold_scores[name].append(sc[name])
            print(f"[GPUKernelRidge] fold done in "
                  f"{time.time() - t0:.1f}s", flush=True)

        return {k: np.array(v) for k, v in fold_scores.items()}

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Union[np.ndarray, float]]:

        raw_scores = self.compute_raw(
            source, target, test_source, test_target, stratify_on)

        processed = {}
        for key, value in raw_scores.items():
            if key in ("preds", "gt", "targets", "coef", "intercept"):
                processed[key] = value
                continue
            ceiled = self.apply_ceiling(value, key)
            ceiled_median = (
                np.median(ceiled, axis=1)
                if ceiled.ndim > 1 else ceiled
            )
            unceiled_median = (
                np.median(value, axis=1)
                if value.ndim > 1 else value
            )
            processed.update({
                f"raw_{key}": value,
                f"ceiled_{key}": ceiled,
                f"median_unceiled_{key}": unceiled_median,
                f"median_ceiled_{key}": ceiled_median,
                f"final_{key}": np.mean(ceiled_median),
                f"final_unceiled_{key}": np.mean(unceiled_median),
            })
        return processed


class InverseKernelRidgeMetric(KernelRidgeMetric):
    """Inverse kernel ridge: predict model features from brain responses.

    Same machinery as :class:`KernelRidgeMetric` but with the source/target
    axes swapped at the entry points. The kernel ``K = T Tᵀ`` is built in
    *response* (brain) space; ridge predicts one column per model-feature.

    Memory budget is dominated by ``K`` (built in brain N), not by the
    feature dim D — so this scales well to wide ``encoder_2x2`` readouts
    (D = 8192). For NSD region benchmarks (N ~ 1000) ``K`` is ~4 MB; for
    TVSDFull averaged-timebin (N ~ 22 000 before FIR subsampling, ~5500
    after the default 4× partition) ``K`` is ~120 MB.

    Ceiling is not meaningful here — the predicted quantities are model
    features, not noise-bounded brain responses — so ``apply_ceiling`` is
    a no-op and only ``raw_*`` / ``median_*`` / ``final_*`` keys are
    emitted (matches the convention used by
    :class:`metrics.ridge.InverseRidgeChunkedMetric`).
    """

    def __init__(
        self,
        delays: List[int] = [0],
        subsample_rate: Optional[int] = None,
        alpha_options: List[float] = _DEFAULT_ALPHAS,
        val_fraction: float = 0.1,
        ceiling: Optional[np.ndarray] = None,
        backend: str = "gpu",
    ):
        # FIR embedding is meaningless for inverse direction (predicting
        # model features from brain) regardless of benchmark — features
        # are stimulus-locked, not TR-locked. Force delays=[0],
        # subsample_rate=1 here so callers can't accidentally drop 75%
        # of training rows by inheriting the Algonauts-style default.
        if list(delays) != [0]:
            print(
                f"[InverseKernelRidgeMetric] ignoring delays={delays}; "
                f"forcing delays=[0] (FIR embedding is meaningless "
                f"when predicting model features from brain)."
            )
        # Inverse direction maps brain (small V) to model features
        # (huge V): CPU K-fold per-α ops on (N, ~10 M) targets are
        # untenable. Default to GPU so the block_V chunked path in
        # GPUKernelRidgeCV is engaged automatically.
        super().__init__(
            delays=[0],
            subsample_rate=1,
            alpha_options=alpha_options,
            val_fraction=val_fraction,
            ceiling=ceiling,
            backend=backend,
        )

    def apply_ceiling(self, scores: np.ndarray,
                      key: Optional[str] = None) -> np.ndarray:
        return scores

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        return super().compute_raw(
            source=target,
            target=source,
            test_source=test_target,
            test_target=test_source,
            stratify_on=stratify_on,
        )

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Union[np.ndarray, float]]:

        raw_scores = self.compute_raw(
            source, target, test_source, test_target, stratify_on)

        processed = {}
        for key, value in raw_scores.items():
            if key in ("preds", "gt", "targets", "coef", "intercept"):
                processed[f"raw_{key}"] = value
                continue
            unceiled_median = (
                np.median(value, axis=1)
                if value.ndim > 1 else value
            )
            processed.update({
                f"raw_{key}": value,
                f"median_{key}": unceiled_median,
                f"final_{key}": np.mean(unceiled_median),
            })
        return processed
