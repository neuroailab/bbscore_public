from typing import Optional, Dict, Union

import numpy as np
import rsatoolbox
import rsatoolbox.rdm.calc as _rsatoolbox_calc
from rsatoolbox.data import Dataset, TemporalDataset
from rsatoolbox.rdm.calc import calc_rdm, calc_rdm_movie
from rsatoolbox.rdm.compare import compare
from rsatoolbox.util.build_rdm import _build_rdms as _rsa_build_rdms

from .base import BaseMetric

# Comparison methods to report
_COMPARISON_METHODS = ['spearman', 'corr', 'kendall', 'cosine']


# ---- rsatoolbox calc_rdm_correlation patch ----
# Stock rsatoolbox uses np.einsum('ik,jk', ma, ma) without optimize=True,
# which is single-threaded and 50-300x slower than a BLAS gemm at the
# (N>=1000, D>=20000) shapes our pipeline produces. Two issues fixed here:
#   1) Replace einsum with `ma @ ma.T` so MKL/OpenBLAS gemm is used.
#      Bit-identical Spearman/Kendall/Cosine; Pearson corr at fp64 ULP.
#   2) Guard zero-norm rows. Stock rsatoolbox divides by 0 when a feature
#      row is constant (dead ReLU layer for a stimulus, etc.), producing
#      NaN entries for every pair involving that condition. Our wrapper
#      then silently masks those pairs from the score, which can bias
#      Spearman down. Here we clamp those rows to 0 (cosine sim 0,
#      distance 1) and emit a warning.


def _rdm_corr_gpu(ma):
    """1 - cosine gram of the row-mean-removed matrix, computed on the GPU.

    Streams `ma` to the device in row chunks. Nothing N x D is ever allocated
    on the host, which is the whole point: the CPU path built two such copies
    and that -- not the gemm -- is what drove the node into THP direct
    compaction (see this script's docstring).

    float32 with TF32 disabled, so each block is a true fp32 gemm. Blocks are
    independent, so the chunking is exact.

    Returns (rdm float32 N x N, n_zero_norm_rows).
    """
    import torch

    N, D = ma.shape
    dev = "cuda"
    # DTYPE MUST FOLLOW THE INPUT. run_multi_bench calls calc_rdm with
    # descriptor='conds', which routes through rsatoolbox's average_dataset_by
    # -- and that upcasts float32 features to float64. Computing in float32
    # here would not be a ULP difference, it would be ~7e-5 relative at
    # D=1.47M. Match whatever the host path would have used.
    tdt = torch.float64 if ma.dtype == np.float64 else torch.float32
    isz = 8 if tdt is torch.float64 else 4
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False   # fp32 gemm, not TF32
    bad_rows = np.zeros(N, dtype=bool)

    def _load(i, n):
        """Rows [i, i+n) mean-removed and L2-normalised, on the device."""
        X = torch.as_tensor(np.ascontiguousarray(ma[i:i + n]),
                            dtype=tdt, device=dev)
        X -= X.mean(dim=1, keepdim=True)
        nrm = X.norm(dim=1, keepdim=True)
        zero = (nrm == 0).squeeze(1)
        if bool(zero.any()):
            bad_rows[i:i + X.shape[0]] |= zero.cpu().numpy()
            nrm = torch.where(nrm == 0, torch.ones_like(nrm), nrm)
        X /= nrm
        X[zero] = 0.0
        return X

    try:
        free = torch.cuda.mem_get_info()[0]
        budget = free - N * N * isz        # leave room for the gram itself
        if N * D * isz < budget * 0.45:    # whole matrix fits: one gemm
            Xn = _load(0, N)
            K = Xn @ Xn.T
            del Xn
        else:
            K = torch.zeros(N, N, dtype=tdt, device=dev)
            chunk = max(1, int(budget * 0.20 / (D * isz)))
            while True:
                try:
                    for i in range(0, N, chunk):
                        Xi = _load(i, chunk)
                        ni = Xi.shape[0]
                        for j in range(i, N, chunk):
                            Xj = Xi if j == i else _load(j, chunk)
                            nj = Xj.shape[0]
                            blk = Xi @ Xj.T
                            K[i:i + ni, j:j + nj] = blk
                            if i != j:
                                K[j:j + nj, i:i + ni] = blk.T
                                del Xj
                            del blk
                        del Xi
                        torch.cuda.empty_cache()
                    break
                except torch.cuda.OutOfMemoryError:
                    if chunk <= 1:
                        raise
                    chunk = max(1, chunk // 2)
                    torch.cuda.empty_cache()
                    print(f"[rsa] gram OOM, retrying with chunk={chunk}",
                          flush=True)
        rdm = (1.0 - K).cpu().numpy()
        del K
        torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return rdm, int(bad_rows.sum())


def _rdm_corr_cpu(ma):
    """Original host path. Kept as the fallback; allocates 2x N x D."""
    norms = np.sqrt(np.einsum('ij,ij->i', ma, ma))
    bad = norms == 0
    n_bad = int(bad.sum())
    if n_bad:
        norms_safe = np.where(bad, 1.0, norms)
        ma = ma / norms_safe[:, None]
        ma[bad] = 0.0
    else:
        ma = ma / norms[:, None]
    return 1.0 - (ma @ ma.T), n_bad


def _fast_calc_rdm_correlation(dataset, descriptor=None):
    # remove_mean=False here: the GPU path does the row-mean removal on the
    # device. That alone drops one full N x D host copy.
    ma, desc = _rsatoolbox_calc._parse_input(
        dataset, descriptor, remove_mean=False)
    try:
        rdm, n_bad = _rdm_corr_gpu(ma)
    except Exception as e:
        print(f"[rsa] GPU RDM unavailable ({e}); falling back to host path",
              flush=True)
        ma = ma - ma.mean(axis=1, keepdims=True)
        rdm, n_bad = _rdm_corr_cpu(ma)
    if n_bad:
        print(f"[rsa] WARNING: {n_bad} zero-variance feature rows "
              "clamped (NaN-safe); pair distances involving them = 1.0")
    return _rsa_build_rdms(rdm, dataset, 'correlation', descriptor, desc)


_rsatoolbox_calc.calc_rdm_correlation = _fast_calc_rdm_correlation
# ---- end patch ----


class RSAMetric(BaseMetric):
    """
    Standard RSA with NaN‐mask unification:
      - source shape: (n_conditions, n_model_features)
      - target shape: (n_conditions, n_brain_channels)
    Reports multiple RDM comparison metrics, ensuring no mismatched NaNs.
    """

    def compute_raw(self, source: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        assert source.ndim == 2, f"source must be 2D, got {source.shape}"
        assert target.ndim == 2, f"target must be 2D, got {target.shape}"
        assert source.shape[0] == target.shape[0], "number of conditions must match"

        # 1) build RDMs
        n_cond = source.shape[0]
        ds_src = Dataset(measurements=source, obs_descriptors={
                         'conds': list(range(n_cond))})
        ds_tgt = Dataset(measurements=target, obs_descriptors={
                         'conds': list(range(n_cond))})
        rdm_src = calc_rdm(ds_src, method='correlation', descriptor='conds')
        rdm_tgt = calc_rdm(ds_tgt, method='correlation', descriptor='conds')

        # 2) extract vectors
        vec_src = rdm_src.get_vectors()
        vec_tgt = rdm_tgt.get_vectors()

        # 3) unify NaN‐mask so both have NaNs in exactly the same positions
        nan_mask = np.isnan(vec_src) | np.isnan(vec_tgt)
        vec_src[nan_mask] = np.nan
        vec_tgt[nan_mask] = np.nan

        # 4) compute each comparison, catching any remaining errors
        scores: Dict[str, float] = {}
        for method in _COMPARISON_METHODS:
            try:
                scores[method] = float(
                    compare(vec_src, vec_tgt, method=method))
            except ValueError:
                # if it still fails (e.g. too few valid entries), return NaN
                scores[method] = np.nan

        return scores

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, float]]:
        src = test_source if test_source is not None else source
        if src.ndim == 3:
            N = src.shape[0]
            src = src.reshape(N, -1)
        tgt = test_target if test_target is not None else target
        rsa_scores = self.compute_raw(src, tgt)
        return {'rsa_scores': rsa_scores}


class TemporalRSAMetric(BaseMetric):
    """
    Static model vs. temporal brain RSA:
      - source shape: (n_conditions, n_model_features)
      - target shape: (n_conditions, n_brain_channels, n_timepoints)
    Reports time-resolved comparisons across multiple metrics.
    """

    def compute_raw(
        self,
        src: np.ndarray,
        tgt: np.ndarray,
    ) -> Dict[str, Union[np.ndarray, Dict[str, np.ndarray]]]:
        n_cond, _, n_time = tgt.shape
        ds_model = Dataset(measurements=src, obs_descriptors={
                           'conds': list(range(n_cond))})
        ds_brain = TemporalDataset(
            measurements=tgt,
            obs_descriptors={'conds': list(range(n_cond))},
            time_descriptors={'time': list(range(n_time))}
        )
        rdm_model = calc_rdm(
            ds_model, method='correlation', descriptor='conds')
        vec_model = rdm_model.get_vectors()
        rdm_brain = calc_rdm_movie(
            ds_brain,
            method='correlation',
            descriptor='conds',
            time_descriptor='time'
        )
        vecs_brain = rdm_brain.get_vectors()
        scores = {m: np.zeros(n_time) for m in _COMPARISON_METHODS}
        for t in range(n_time):
            for m in _COMPARISON_METHODS:
                scores[m][t] = compare(vec_model, vecs_brain[t], method=m)
        return scores

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, float]]:
        src = test_source if test_source is not None else source
        tgt = test_target if test_target is not None else target

        # Handle source dimensionality
        if src.ndim != 2:
            original_shape = src.shape
            src = src.reshape(src.shape[0], -1)
            print(
                f"Reshaped source from {src.ndim}D {original_shape} to 2D {src.shape}")

        assert tgt.ndim == 3, f"target must be 3D, got {tgt.shape}"
        assert src.shape[0] == tgt.shape[0], "number of conditions must match"
        scores = self.compute_raw(src, tgt)
        return {'rsa_scores': scores}


class RepetitionRSAMetric(BaseMetric):
    """
    Crossnobis RSA for repeated measurements:
      - source shape: (n_conditions, n_model_features)
      - target shape: (n_conditions, n_reps, n_brain_channels)
    Reports multiple comparison metrics against crossnobis brain RDM.
    """

    def compute_raw(
        self,
        src: np.ndarray,
        tgt: np.ndarray,
    ) -> Dict[str, Dict[str, float]]:
        n_cond, n_rep, _ = tgt.shape
        ds_model = Dataset(measurements=src, obs_descriptors={
                           'conds': list(range(n_cond))})
        rdm_model = calc_rdm(
            ds_model, method='correlation', descriptor='conds')
        vec_model = rdm_model.get_vectors()
        meas = tgt.reshape(n_cond * n_rep, -1)
        conds = np.repeat(np.arange(n_cond), n_rep).tolist()
        runs = np.tile(np.arange(n_rep), n_cond).tolist()
        ds_brain = Dataset(
            measurements=meas,
            obs_descriptors={'conds': conds, 'runs': runs}
        )
        rdm_brain = calc_rdm(
            ds_brain,
            method='crossnobis',
            descriptor='conds',
            cv_descriptor='runs'
        )
        vec_brain = rdm_brain.get_vectors()
        return {m: float(compare(vec_model, vec_brain, method=m)) for m in _COMPARISON_METHODS}

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, float]]:
        src = test_source if test_source is not None else source
        tgt = test_target if test_target is not None else target
        assert src.ndim == 2, f"source must be 2D, got {src.shape}"
        assert tgt.ndim == 3, f"target must be 3D, got {tgt.shape}"
        n_cond, n_rep, _ = tgt.shape
        assert src.shape[0] == n_cond, "number of conditions must match"
        scores = self.compute_raw(src, tgt)
        return {'rsa_scores': scores}


class DynamicRSAMetric(BaseMetric):
    """
    Time-generalization RSA for dynamic model & brain:
      - source shape: (n_conditions, n_time_model, n_model_features)
      - target shape: (n_conditions, n_time_brain, n_brain_channels)
    Supports lock-step or cross-temporal generalization, reporting multiple metrics.
    """

    def compute_raw(
        self,
        src: np.ndarray,
        tgt: np.ndarray,
    ) -> Dict[str, Union[np.ndarray, Dict[str, Union[np.ndarray, Dict[str, np.ndarray]]]]]:
        # model RDM movie
        ds_model = TemporalDataset(
            measurements=src,
            obs_descriptors={'conds': list(range(n_cond_s))},
            time_descriptors={'time': list(range(t_s))}
        )
        rdm_m = calc_rdm_movie(
            ds_model, method='correlation', descriptor='conds', time_descriptor='time')
        vecs_m = rdm_m.get_vectors()
        # brain RDM movie
        ds_brain = TemporalDataset(
            measurements=tgt,
            obs_descriptors={'conds': list(range(n_cond_t))},
            time_descriptors={'time': list(range(t_t))}
        )
        rdm_b = calc_rdm_movie(
            ds_brain, method='correlation', descriptor='conds', time_descriptor='time')
        vecs_b = rdm_b.get_vectors()
        # choose lock-step or generalization based on stratify_on
        # repurpose stratify_on as flag for gen
        generalization = bool(stratify_on)
        if not generalization:
            assert t_s == t_t, "time dims must match for lock-step RSA"
            scores = {m: np.zeros(t_s) for m in _COMPARISON_METHODS}
            for i in range(t_s):
                for m in _COMPARISON_METHODS:
                    scores[m][i] = compare(vecs_m[i], vecs_b[i], method=m)
            return {'times': np.arange(t_s), 'metrics': scores}
        gen = {m: np.zeros((t_s, t_t)) for m in _COMPARISON_METHODS}
        for i in range(t_s):
            for j in range(t_t):
                for m in _COMPARISON_METHODS:
                    gen[m][i, j] = compare(vecs_m[i], vecs_b[j], method=m)
        return {'times_model': np.arange(t_s), 'times_brain': np.arange(t_t), 'gen_matrices': gen}

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, float]]:
        src = test_source if test_source is not None else source
        tgt = test_target if test_target is not None else target
        assert src.ndim == 3, f"source must be 3D, got {src.shape}"
        assert tgt.ndim == 3, f"target must be 3D, got {tgt.shape}"
        n_cond_s, t_s, _ = src.shape
        n_cond_t, t_t, _ = tgt.shape
        assert n_cond_s == n_cond_t, "conditions must match"
        scores = self.compute_raw(src, tgt)
        return {'rsa_scores': scores}


class TemporalRepetitionRSAMetric(BaseMetric):
    """
    Crossnobis time-resolved RSA:
      - source shape : (n_conditions, n_model_features)
      - target shape : (n_conditions, n_reps, n_brain_channels, n_timepoints)
    Reports time-resolved RDM similarity across multiple metrics using cross-validated Mahalanobis.
    """

    def compute_raw(
        self,
        src: np.ndarray,
        tgt: np.ndarray,
    ) -> Dict[str, Union[np.ndarray, Dict[str, np.ndarray]]]:
        # model RDM
        ds_model = Dataset(measurements=src, obs_descriptors={
                           'conds': list(range(n_cond))})
        rdm_model = calc_rdm(
            ds_model, method='correlation', descriptor='conds')
        vec_model = rdm_model.get_vectors()
        # flatten reps into runs and build temporal dataset
        meas = tgt.reshape(n_cond * n_rep, n_chan, n_time)
        conds = np.repeat(np.arange(n_cond), n_rep).tolist()
        runs = np.tile(np.arange(n_rep), n_cond).tolist()
        ds_brain = TemporalDataset(
            measurements=meas,
            obs_descriptors={'conds': conds, 'runs': runs},
            time_descriptors={'time': list(range(n_time))}
        )
        rdm_brain_movie = calc_rdm_movie(
            ds_brain,
            method='crossnobis',
            descriptor='conds',
            cv_descriptor='runs',
            time_descriptor='time'
        )
        vecs_b = rdm_brain_movie.get_vectors()
        scores = {m: np.zeros(n_time) for m in _COMPARISON_METHODS}
        for t in range(n_time):
            for m in _COMPARISON_METHODS:
                scores[m][t] = compare(vec_model, vecs_b[t], method=m)
        return {'times': np.arange(n_time), 'metrics': scores}

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, float]]:
        src = test_source if test_source is not None else source
        tgt = test_target if test_target is not None else target
        assert src.ndim == 2, f"source must be 2D, got {src.shape}"
        assert tgt.ndim == 4, f"target must be 4D, got {tgt.shape}"
        n_cond, n_rep, n_chan, n_time = tgt.shape
        assert src.shape[0] == n_cond, "number of conditions must match"
        scores = self.compute_raw(src, tgt)
        return {'rsa_scores': scores}
