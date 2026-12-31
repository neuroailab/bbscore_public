from typing import List, Optional, Dict, Union
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import r2_score
from tqdm import tqdm

from .base import BaseMetric
from .utils import pearson_correlation_scorer


class BidirectionalMappingMetric(BaseMetric):
    """Ridge maps in both directions between model and brain.

    Keys "pearson" and "r2" score source -> target (model -> brain),
    one value per brain unit, and take the brain ceiling. Keys
    "pearson_ts" and "r2_ts" score target -> source (brain -> model),
    one value per model unit. Model units are noise-free, so these
    keys take no ceiling: their ceiled values equal the raw ones.
    Arrays are (n_folds, n_units), or (1, n_units) with a test set.
    """

    def __init__(
        self,
        alpha_options: List[float] = [
            1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
            0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10
        ],
        ceiling: Optional[float] = None,
        score_type: str = "pearson",
    ):
        super().__init__(ceiling)
        self.alpha_options = alpha_options
        self.score_type = score_type

    def gridsearch_ridge(self, X: np.ndarray, y: np.ndarray) -> float:
        ridge_cv = RidgeCV(alphas=self.alpha_options,
                           store_cv_results=False, alpha_per_target=True)
        ridge_cv.fit(X, y)
        return ridge_cv.alpha_

    def apply_ceiling(self, scores, key=None):
        # Brain -> model scores predict noise-free model units.
        if key is not None and key.endswith("_ts"):
            return scores
        return super().apply_ceiling(scores, key)

    def _ridge(self):
        return RidgeCV(alphas=self.alpha_options, store_cv_results=False,
                       alpha_per_target=True)

    @staticmethod
    def _score(y_true, y_pred):
        n = y_true.shape[1]
        return {
            "pearson": np.array([pearson_correlation_scorer(
                y_true[:, i], y_pred[:, i]) for i in range(n)]),
            "r2": np.array([r2_score(y_true[:, i], y_pred[:, i])
                            for i in range(n)]),
        }

    def _score_both(self, src_tr, tgt_tr, src_te, tgt_te):
        """Fit both directions on train, score both on test."""
        st = self._score(tgt_te, self._ridge().fit(src_tr, tgt_tr)
                         .predict(src_te))
        ts = self._score(src_te, self._ridge().fit(tgt_tr, src_tr)
                         .predict(tgt_te))
        return {"pearson": st["pearson"], "r2": st["r2"],
                "pearson_ts": ts["pearson"], "r2_ts": ts["r2"]}

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
        n_splits: int = 10,
        random_state: int = 42,
    ) -> Dict[str, np.ndarray]:

        if test_source is not None and test_target is not None:
            scores = self._score_both(source, target,
                                      test_source, test_target)
            return {k: v[None, :] for k, v in scores.items()}

        if stratify_on is not None:
            if len(stratify_on) != source.shape[0]:
                raise ValueError(
                    "Length of stratify_on must match source and target "
                    "for StratifiedKFold.")
            print(f"Using Stratified K-Fold with {n_splits} splits.")
            kf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                 random_state=random_state)
            split_iterator = kf.split(source, stratify_on)
        else:
            print(f"Using Standard K-Fold with {n_splits} splits.")
            kf = KFold(n_splits=n_splits, shuffle=True,
                       random_state=random_state)
            split_iterator = kf.split(source)

        folds = []
        for train_idx, val_idx in tqdm(split_iterator, total=n_splits,
                                       desc="Folds"):
            folds.append(self._score_both(
                source[train_idx], target[train_idx],
                source[val_idx], target[val_idx]))
        return {k: np.stack([f[k] for f in folds]) for k in folds[0]}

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
        if not isinstance(raw_scores, dict):
            return raw_scores  # Early return (for RSA, etc.)

        processed_scores = {}
        for key, value in raw_scores.items():
            ceiled_scores = self.apply_ceiling(value, key)
            ceiled_median_scores = (
                np.median(ceiled_scores, axis=1)
                if ceiled_scores.ndim > 1
                else ceiled_scores
            )
            unceiled_median_scores = (
                np.median(value, axis=1)
                if value.ndim > 1
                else value
            )
            final_ceiled_score = np.mean(ceiled_median_scores)
            final_unceiled_score = np.mean(unceiled_median_scores)

            if key not in ['preds', 'targets']:
                processed_scores.update({
                    f"raw_{key}": value,
                    f"ceiled_{key}": ceiled_scores,
                    f"median_unceiled_{key}": unceiled_median_scores,
                    f"median_ceiled_{key}": ceiled_median_scores,
                    f"final_{key}": final_ceiled_score,
                    f"final_unceiled_{key}": final_unceiled_score,
                })
            else:
                processed_scores.update({
                    f"raw_{key}": value,
                })

        return processed_scores
