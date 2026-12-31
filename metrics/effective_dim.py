from typing import Optional, Dict, Tuple, Union

import numpy as np

from .base import BaseMetric

try:
    from scipy.linalg.blas import dsyrk
    _HAVE_SYRK = True
except Exception:  # pragma: no cover
    _HAVE_SYRK = False


def _pr_from_sums(s1: float, s2: float) -> float:
    if s2 <= 0.0:
        return float("nan")
    return (s1 * s1) / s2


def _gram_pr_sums(X: np.ndarray) -> Tuple[float, float]:
    """Return (sum_eigvals, sum_eigvals_squared) of the sample covariance.

    For mean-centered Xc of shape [N, D] and symmetric PSD gram G = Xc @ Xc.T:
        sum(eigvals(cov))  = trace(G)
        sum(eigvals(cov)²) = ||G||_F²
    Both are theorems (trace = sum of eigvals, Frobenius² = sum of eigvals²
    for symmetric matrices), so this is mathematically identical to running
    eigvalsh(G) and applying the participation-ratio formula — minus the
    O(N³) eigendecomposition.

    With scipy available, the matmul uses dsyrk (symmetric rank-k update),
    which fills only the upper triangle of G — roughly half the FLOPs of a
    full GEMM. Without scipy, falls back to X @ X.T.

    Mean centering is in-place on the fp64 buffer so we avoid one full copy.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    X -= X.mean(axis=0, keepdims=True)

    if _HAVE_SYRK:
        # Upper triangle of X @ X.T; lower triangle is unspecified (treat as 0).
        gram_upper = dsyrk(alpha=1.0, a=X, trans=0, lower=0)
        diag = np.diagonal(gram_upper).copy()
        s1 = float(diag.sum())
        # ||A||_F² for symmetric A with upper triangle U (incl. diagonal) and
        # zero lower triangle:
        #   ||A||_F² = sum(diag²) + 2 * sum(upper-off-diag²)
        #            = 2 * sum(U²) - sum(diag²)
        gram_sq_sum = float(np.einsum("ij,ij->", gram_upper, gram_upper))
        diag_sq_sum = float(diag @ diag)
        s2 = 2.0 * gram_sq_sum - diag_sq_sum
    else:
        gram = X @ X.T  # full symmetric
        s1 = float(np.trace(gram))
        s2 = float(np.einsum("ij,ij->", gram, gram))

    return s1, s2


class EffectiveDimMetric(BaseMetric):
    """Effective dimensionality (participation ratio) of flat source features.

    n2 = (Σ λ)² / Σ(λ²) on the eigenvalues of the sample covariance of the
    flattened source features ([N, -1]). Target is ignored.

    Bypasses eigendecomposition: computes sum(eigvals) and sum(eigvals²) as
    trace(G) and ||G||_F² for the gram matrix G = Xc Xc.T, which is exact for
    symmetric PSD matrices. Uses BLAS dsyrk where available (~2x over GEMM on
    the symmetric matmul) and an in-place mean center to halve peak memory.

    Reference: Del Giudice (2021), "Effective Dimensionality: A Tutorial",
    Multivariate Behavioral Research 56(3):527-542. The n2 form is the
    participation ratio, scale-invariant w.r.t. eigenvalue normalization.
    """

    @staticmethod
    def _flatten(x: np.ndarray) -> np.ndarray:
        if x.ndim < 2:
            raise ValueError(
                f"source must have a batch dim and at least one feature dim; got {x.shape}"
            )
        return x.reshape(x.shape[0], -1)

    def compute_raw(
        self,
        source: np.ndarray,
        target: Optional[np.ndarray] = None,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Union[float, int]]:
        src = test_source if test_source is not None else source
        X = self._flatten(np.asarray(src))
        N, D = X.shape
        s1, s2 = _gram_pr_sums(X)
        ed = _pr_from_sums(s1, s2)
        return {
            "effective_dim": float(ed),
            "n_samples": int(N),
            "n_features_flat": int(D),
            "sum_eigvals": float(s1),
            "sum_eigvals_squared": float(s2),
        }

    def compute(
        self,
        source: np.ndarray,
        target: Optional[np.ndarray] = None,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, Union[float, int]]]:
        scores = self.compute_raw(
            source=source,
            target=target,
            test_source=test_source,
            test_target=test_target,
            stratify_on=stratify_on,
        )
        return {"effective_dim_scores": scores}
