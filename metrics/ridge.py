from typing import List, Optional, Dict, Callable, Union, Tuple
import numpy as np
import torch
from tqdm import tqdm
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split, KFold

from .base import BaseMetric
from .utils import run_kfold_cv, run_kfold_cv_chunked, run_eval_chunked, run_eval, pearson_correlation_scorer
# Import TorchRidge from utils
from .utils import TorchRidge, TorchRidgeCV, TorchElasticNetCV, TorchConstrainedRidgeCV, TorchBlockRidgeCV


try:
    import cuml.accel
    cuml.accel.install()
except Exception:  # pragma: no cover – silently fall back to sklearn
    print(
        "cuML not installed, falling back to scikit‑learn.\n"
        "cuML can speed up linear probes ~50× on GPU; install via:"
        " https://docs.rapids.ai/api/cuml/stable/"
    )


class RidgeMetric(BaseMetric):
    def __init__(
        self,
        alpha_options: List[float] = [
            1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
            0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10
        ],
        ceiling: Optional[float] = None,
        mode: Optional[str] = "sklearn",
        subsample_features_for_alpha: Optional[int] = None,
    ):
        """
        Args:
            alpha_options: List of alpha values to try during cross-validation.
            ceiling: Optional ceiling value for score normalization.
            mode: Either "sklearn" or "torch" for the backend.
            subsample_features_for_alpha: If set, use a random subset of this many
                features to find the optimal alpha via RidgeCV, then train the final
                model with all features using Ridge(alpha=best_alpha). This speeds up
                alpha selection significantly for high-dimensional features.
                Set to None to disable (default behavior using full RidgeCV).
                Recommended value: 2000-5000 for large models.
        """
        super().__init__(ceiling)
        self.alpha_options = alpha_options
        self.mode = mode
        self.subsample_features_for_alpha = subsample_features_for_alpha

    def _find_best_alpha_subsampled(
        self,
        source: np.ndarray,
        target: np.ndarray,
        n_subsample: int,
        random_state: int = 42,
    ) -> float:
        """
        Find the best alpha using a random subset of features.

        Args:
            source: Full feature array (N, D)
            target: Target array (N, T)
            n_subsample: Number of features to subsample
            random_state: Random seed for reproducibility

        Returns:
            Best alpha value found on subsampled features
        """
        n_features = source.shape[1]

        if n_features <= n_subsample:
            # No need to subsample
            cv_model = RidgeCV(alphas=self.alpha_options,
                               store_cv_results=False)
            cv_model.fit(source, target)
            return cv_model.alpha_

        # Subsample features
        rng = np.random.RandomState(random_state)
        feature_indices = rng.choice(
            n_features, size=n_subsample, replace=False)
        source_sub = source[:, feature_indices]

        # Find best alpha on subsampled features
        cv_model = RidgeCV(alphas=self.alpha_options, store_cv_results=False)
        cv_model.fit(source_sub, target)

        return cv_model.alpha_

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:

        scoring_funcs = {
            "pearson": lambda y_true, y_pred: np.array([pearson_correlation_scorer(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]),
            "r2": lambda y_true, y_pred: np.array([r2_score(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]),
        }

        if source.ndim > 2:
            N = source.shape[0]
            source = source.reshape(N, -1)
            if test_source is not None:
                N_test = test_source.shape[0]
                test_source = test_source.reshape(N_test, -1)

        if self.mode == "sklearn":
            # Check if we should use subsampled alpha search
            if (self.subsample_features_for_alpha is not None and
                    source.shape[1] > self.subsample_features_for_alpha):
                # Fast path: find alpha on subsampled features, then use Ridge with fixed alpha
                best_alpha = self._find_best_alpha_subsampled(
                    source, target, self.subsample_features_for_alpha
                )

                def model_factory():
                    return Ridge(alpha=best_alpha)
            else:
                # Standard path: full RidgeCV
                def model_factory():
                    return RidgeCV(alphas=self.alpha_options,
                                   store_cv_results=False, alpha_per_target=True)
        else:
            X_train_param, X_val_param, y_train_param, y_val_param = train_test_split(
                source, target, test_size=0.1, random_state=42)
            best_alpha = None
            best_score = -np.inf
            for alpha in self.alpha_options:
                model = TorchRidge(alpha=alpha)
                model.fit(X_train_param, y_train_param)
                preds_val = model.predict(X_val_param)
                if isinstance(preds_val, torch.Tensor):
                    preds_val = preds_val.cpu().numpy()
                score_pearson = np.array([r2_score(
                    y_val_param[:, i], preds_val[:, i]) for i in range(y_val_param.shape[1])])
                if score_pearson.mean() > best_score:
                    best_score = score_pearson.mean()
                    best_alpha = alpha

            def model_factory(): return TorchRidge(alpha=best_alpha)

        if test_source is None:
            return run_kfold_cv(model_factory, source, target, scoring_funcs, stratify_on=stratify_on)
        return run_eval(model_factory, source, target, test_source, test_target, scoring_funcs)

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
            if key in ['preds', 'gt', 'targets', 'coef', 'intercept'] or 'alpha' in key or 'trial_based_raw_' in key:
                processed_scores.update({f"{key}": value})
            else:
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
                processed_scores.update({
                    f"raw_{key}": value,
                    f"ceiled_{key}": ceiled_scores,
                    f"median_unceiled_{key}": unceiled_median_scores,
                    f"median_ceiled_{key}": ceiled_median_scores,
                    f"final_{key}": final_ceiled_score,
                    f"final_unceiled_{key}": final_unceiled_score,
                })

        return processed_scores


class RidgeAutoMetric(BaseMetric):
    def __init__(
        self,
        alpha_options: List[float] = [
            1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
            0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10
        ],
        ceiling: Optional[float] = None,
            mode: Optional[str] = "auto"):
        super().__init__(ceiling)
        self.alpha_options = alpha_options
        self.mode = mode

    def compute_raw(
            self,
            source,
            target,
            test_source=None,
            test_target=None,
            stratify_on=None
    ):
        # Flatten inputs
        if source.ndim > 2:
            source = source.reshape(source.shape[0], -1)
            if test_source is not None:
                test_source = test_source.reshape(test_source.shape[0], -1)

        # Logic to choose solver
        total_elements = source.shape[0] * source.shape[1]
        use_torch, use_lasso, use_elastic = False, False, False

        if self.mode == 'auto' and total_elements > 2e9:
            # > 2 Billion elements implies > 16GB float64.
            use_torch = True

        scoring_funcs = {
            "pearson": lambda y_t, y_p: np.array([pearson_correlation_scorer(y_t[:, i], y_p[:, i]) for i in range(y_t.shape[1])]),
            "r2": lambda y_t, y_p: np.array([r2_score(y_t[:, i], y_p[:, i]) for i in range(y_t.shape[1])]),
        }

        if use_torch or self.mode == 'torch':
            print("⚡ Switching to GPU-Optimized TorchRidge (Float32)...")

            # We do NOT split here anymore. We pass the factory the class that
            # handles internal splitting inside .fit()

            # Auto-detect device
            device = "cuda" if torch.cuda.is_available() else "cpu"

            def model_factory():
                return TorchRidgeCV(self.alpha_options, device=device)
        elif self.mode == 'lasso':
            # Auto-detect device
            device = "cuda" if torch.cuda.is_available() else "cpu"

            def model_factory():
                return TorchElasticNetCV(self.alpha_options, device=device)
        elif self.mode == 'elastic':
            # Auto-detect device
            device = "cuda" if torch.cuda.is_available() else "cpu"

            def model_factory():
                return TorchElasticNetCV(self.alpha_options, l1_ratio=0.5, device=device)
        elif self.mode == 'woodbury':
            # Auto-detect device
            device = "cuda" if torch.cuda.is_available() else "cpu"

            def model_factory():
                return TorchConstrainedRidgeCV(self.alpha_options, device=device)
        elif self.mode == 'block':
            # Auto-detect device
            device = "cuda" if torch.cuda.is_available() else "cpu"

            def model_factory():
                return TorchBlockRidgeCV(self.alpha_options, device=device)
        else:
            def model_factory():
                return RidgeCV(alphas=self.alpha_options, store_cv_results=False)

        if test_source is not None:
            return run_eval(model_factory, source, target, test_source, test_target, scoring_funcs)

        from .utils import run_kfold_cv
        return run_kfold_cv(model_factory, source, target, scoring_funcs, stratify_on=stratify_on)

    def compute(self, source, target, test_source=None, test_target=None, stratify_on=None):
        raw_scores = self.compute_raw(
            source, target, test_source, test_target, stratify_on)
        if not isinstance(raw_scores, dict):
            return raw_scores

        processed_scores = {}
        for key, value in raw_scores.items():
            if key in ['preds', 'gt', 'targets', 'coef', 'intercept'] or 'alpha' in key or 'trial_based_raw_' in key:
                processed_scores.update({f"{key}": value})
            else:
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
                processed_scores.update({
                    f"raw_{key}": value,
                    f"ceiled_{key}": ceiled_scores,
                    f"median_unceiled_{key}": unceiled_median_scores,
                    f"median_ceiled_{key}": ceiled_median_scores,
                    f"final_{key}": final_ceiled_score,
                    f"final_unceiled_{key}": final_unceiled_score,
                })
        return processed_scores


class TorchRidgeMetric(RidgeAutoMetric):
    def __init__(
        self,
        ceiling: Optional[float] = None,
    ):
        super().__init__(ceiling=ceiling, mode='torch')


class TorchLassoMetric(RidgeAutoMetric):
    def __init__(
        self,
        ceiling: Optional[float] = None,
    ):
        super().__init__(ceiling=ceiling, mode='lasso')


class TorchElasticMetric(RidgeAutoMetric):
    def __init__(
        self,
        ceiling: Optional[float] = None,
    ):
        super().__init__(ceiling=ceiling, mode='elastic')


class TorchWoodburyMetric(RidgeAutoMetric):
    def __init__(
        self,
        ceiling: Optional[float] = None,
    ):
        super().__init__(ceiling=ceiling, mode='woodbury')


class TorchBlockMetric(RidgeAutoMetric):
    def __init__(
        self,
        ceiling: Optional[float] = None,
    ):
        super().__init__(ceiling=ceiling, mode='block')


class RidgeChunkedMetric(RidgeMetric):
    def __init__(
        self,
        ceiling: Optional[float] = None,
        chunk_size=4000,
        subsample_features_for_alpha: Optional[int] = None,
    ):
        """
        Args:
            ceiling: Optional ceiling value for score normalization.
            chunk_size: Number of target columns to process per chunk.
            subsample_features_for_alpha: If set, use a random subset of this many
                features to find the optimal alpha via RidgeCV, then train the final
                model with all features using Ridge(alpha=best_alpha). This speeds up
                alpha selection significantly for high-dimensional features.
                Set to None to disable (default behavior using full RidgeCV).
                Recommended value: 2000-5000 for large models.
        """
        super().__init__(ceiling=ceiling,
                         subsample_features_for_alpha=subsample_features_for_alpha)
        self.chunk_size = chunk_size

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:

        scoring_funcs = {
            "pearson": lambda y_true, y_pred: np.array([pearson_correlation_scorer(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]),
            "r2": lambda y_true, y_pred: np.array([r2_score(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]),
        }

        if source.ndim > 2:
            N = source.shape[0]
            source = source.reshape(N, -1)
            if test_source is not None:
                N_test = test_source.shape[0]
                test_source = test_source.reshape(N_test, -1)

        # Check if we should use subsampled alpha search
        if (self.subsample_features_for_alpha is not None and
                source.shape[1] > self.subsample_features_for_alpha):
            # Fast path: find alpha on subsampled features, then use Ridge with fixed alpha
            best_alpha = self._find_best_alpha_subsampled(
                source, target, self.subsample_features_for_alpha
            )

            def model_factory():
                return Ridge(alpha=best_alpha)
        else:
            # This model factory uses the array of per-dimension alphas
            # when alpha_per_target=True is handled by your Ridge class/fork.
            def model_factory():
                return RidgeCV(
                    alphas=self.alpha_options,
                    store_cv_results=False,
                    alpha_per_target=True,
                )

        # if we have a trial axis, flatten it
        if target.ndim == 3:
            return self._compute_raw_3d(
                source,
                target,
                test_source,
                test_target,
                scoring_funcs,
                model_factory,
                stratify_on,
            )

        # Now run your chunked cross-validation with the fixed alpha array.
        if test_source is None:
            return run_kfold_cv_chunked(model_factory, source, target, scoring_funcs, self.chunk_size, stratify_on=stratify_on)
        return run_eval_chunked(model_factory, source, target, test_source, test_target, scoring_funcs, self.chunk_size)

    def _compute_raw_3d(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray],
        test_target: Optional[np.ndarray],
        scoring_funcs: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]],
        model_factory: Callable[[], RidgeCV],
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Helper for 3D targets (N, M, T): flattens M×T, runs CV or eval, then
        reshapes and averages over the trial axis.
        """
        N, n_reps, n_voxels = target.shape
        target_flat = target.reshape(N, -1)

        if test_target is not None:
            N_test, n_reps_test, _ = test_target.shape
            test_target_flat = test_target.reshape(N_test, -1)
        else:
            test_target_flat = None

        if test_source is None:
            raw_flat = run_kfold_cv_chunked(
                model_factory,
                source,
                target_flat,
                scoring_funcs,
                self.chunk_size,
                stratify_on=stratify_on,
            )
        else:
            # ── Expand the 2D eval into per-rep loops, using run_eval_chunked to do
            #    all the chunked‐voxel work, then average over test reps ──
            raw_flat: Dict[str, List[np.ndarray]] = {
                name: [] for name in scoring_funcs}

            # for each training repetition…
            for train_rep in tqdm(range(n_reps), desc="Train reps"):
                # shape (N, n_voxels)
                y_train_rep = target[:, train_rep, :]

                # collect this train_rep’s scores on each test trial
                rep_scores: Dict[str, List[np.ndarray]] = {
                    name: [] for name in scoring_funcs
                }

                for test_rep in tqdm(range(n_reps_test), desc="Test reps", leave=False):
                    # shape (N_test, n_voxels)
                    y_val_rep = test_target[:, test_rep, :]

                    # chunked eval on this train–test pair
                    eval_scores = run_eval_chunked(
                        model_factory,
                        source,
                        y_train_rep,
                        test_source,
                        y_val_rep,
                        scoring_funcs,
                        self.chunk_size,
                    )
                    for name, fold_arr in eval_scores.items():
                        # fold_arr.shape == (n_folds, n_voxels); average over folds
                        rep_scores[name].append(fold_arr.mean(axis=0))

                # now average across the test-trial axis → one vector of length n_voxels
                for name, arr_list in rep_scores.items():
                    # stack into (n_reps_test, n_voxels) then mean→(n_voxels,)
                    mean_over_tests = np.stack(arr_list, axis=0).mean(axis=0)
                    raw_flat[name].append(mean_over_tests)

            # flatten each name’s list (n_reps × n_voxels → n_reps*n_voxels)
            raw_flat = {name: np.concatenate(v, axis=0)
                        for name, v in raw_flat.items()}

        # Reshape back to (M, T) and average over T
        raw: Dict[str, np.ndarray] = {}
        for name, scores_flat in raw_flat.items():
            # if eval‐mode, scores_flat has length n_reps*n_voxels:
            scores = scores_flat.reshape(
                n_reps, n_voxels) if test_source is not None else scores_flat.reshape(10, n_reps, n_voxels)
            raw[name] = scores.mean(axis=1)   # one score per train repetition
            # full per-voxel map
            raw['trial_based_raw_'+name] = scores

        return raw


class Ridge3DChunkedMetric(RidgeMetric):
    def __init__(
        self,
        ceiling: Optional[float] = None,
        chunk_size=4000,
        subsample_features_for_alpha: Optional[int] = None,
    ):
        super().__init__(ceiling=ceiling,
                         subsample_features_for_alpha=subsample_features_for_alpha)
        self.chunk_size = chunk_size

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        # Expects format (N, number of voxels, timebins)
        assert target.ndim == 3

        if source.ndim > 2:
            N = source.shape[0]
            source = source.reshape(N, -1)
            if test_source is not None:
                N_test = test_source.shape[0]
                test_source = test_source.reshape(N_test, -1)

        scoring_funcs = {
            "pearson": lambda y_true, y_pred: np.array([pearson_correlation_scorer(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]),
            "r2": lambda y_true, y_pred: np.array([r2_score(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]),
        }

        if (self.subsample_features_for_alpha is not None and
                source.shape[1] > self.subsample_features_for_alpha):
            target_flat_for_alpha = target.reshape(target.shape[0], -1)
            best_alpha = self._find_best_alpha_subsampled(
                source, target_flat_for_alpha, self.subsample_features_for_alpha
            )

            def model_factory():
                return Ridge(alpha=best_alpha)
        else:
            def model_factory():
                return RidgeCV(
                    alphas=self.alpha_options,
                    store_cv_results=False,
                    alpha_per_target=True,
                )

        return self._compute_raw(source,
                                 target,
                                 test_source,
                                 test_target,
                                 scoring_funcs,
                                 model_factory,
                                 stratify_on,
                                 )

    def _compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray],
        test_target: Optional[np.ndarray],
        scoring_funcs: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]],
        model_factory: Callable[[], RidgeCV],
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:

        N, n_voxels, t = target.shape
        target_flat = target.reshape(N, -1)

        if test_target is not None:
            N_test, n_reps_test, _ = test_target.shape
            test_target_flat = test_target.reshape(N_test, -1)
        else:
            test_target_flat = None

        if test_source is None:
            raw_flat = run_kfold_cv_chunked(
                model_factory,
                source,
                target_flat,
                scoring_funcs,
                self.chunk_size,
                stratify_on=stratify_on,
            )
        else:
            # raw_flat = run_eval_chunked(model_factory, source, target_flat,
            #                            test_source, test_target_flat, scoring_funcs, self.chunk_size)
            raw_flat = run_eval(model_factory, source, target_flat,
                                test_source, test_target_flat, scoring_funcs)
        raw: Dict[str, np.ndarray] = {}
        for name, scores_flat in raw_flat.items():
            if name in ['coef', 'intercept']:
                raw[name] = scores_flat
                continue
            scores = scores_flat.reshape(
                n_voxels, t) if test_source is not None else scores_flat.reshape(10, n_voxels, t)
            raw[name] = scores                # full per-voxel map

        return raw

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

        processed_scores = {}
        for key, value in raw_scores.items():
            if key in ['coef', 'intercept']:
                processed_scores.update({
                    f"{key}": value,
                })
                continue
            ceiled_scores = self.apply_ceiling(value, key)
            ceiled_median_scores = (
                np.median(ceiled_scores, axis=1)
                if ceiled_scores.ndim > 2
                else np.median(ceiled_scores, axis=0)
            )

            unceiled_median_scores = (
                np.median(value, axis=1)
                if value.ndim > 2
                else np.median(value, axis=0)
            )
            if ceiled_median_scores.ndim == 2:
                final_ceiled_score = np.mean(ceiled_median_scores, axis=0)
                final_unceiled_score = np.mean(unceiled_median_scores, axis=0)
            else:
                final_ceiled_score = ceiled_median_scores
                final_unceiled_score = unceiled_median_scores

            if key not in ['preds', 'gt', 'targets']:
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


class Ridge3DPerBinMetric(Ridge3DChunkedMetric):
    """Per-timebin diagonal ridge: fit source[:, t, :] -> target[:, :, t] independently for each t.

    Requires source.shape[1] == target.shape[2] (model timebins == neural timebins).
    Yields scores of shape (10, n_voxels, T) for k-fold, (n_voxels, T) for train-val,
    matching Ridge3DChunkedMetric's contract so the inherited `compute` handles reduction.
    """

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        assert target.ndim == 3, f"target must be (N, n_voxels, T); got {target.shape}"
        assert source.ndim == 3, (
            "source must be (N, T, D) for per-bin ridge. Run a temporally unrolled "
            f"model (e.g., a cornet_rt_* variant) and FeatureExtractor with sequence_mode='all'. Got {source.shape}"
        )
        T_model = source.shape[1]
        T_neural = target.shape[2]
        assert T_model == T_neural, (
            f"Per-bin ridge needs matching temporal axes; source T={T_model} != target T={T_neural}."
        )
        if test_source is not None:
            assert test_source.ndim == 3 and test_source.shape[1] == T_model, (
                f"test_source must be (N, {T_model}, D); got {test_source.shape}"
            )
        if test_target is not None:
            assert test_target.ndim == 3 and test_target.shape[2] == T_neural, (
                f"test_target must be (N, *, {T_neural}); got {test_target.shape}"
            )

        scoring_funcs = {
            "pearson": lambda y_true, y_pred: np.array([pearson_correlation_scorer(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]),
            "r2": lambda y_true, y_pred: np.array([r2_score(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]),
        }

        def model_factory():
            return RidgeCV(
                alphas=self.alpha_options,
                store_cv_results=False,
                alpha_per_target=True,
            )

        per_bin_raw = []
        for t in tqdm(range(T_model), desc="Per-timebin ridge", leave=False):
            X_t = source[:, t, :]
            y_t = target[:, :, t]
            if test_source is None:
                raw_t = run_kfold_cv_chunked(
                    model_factory, X_t, y_t, scoring_funcs,
                    self.chunk_size, stratify_on=stratify_on,
                )
            else:
                X_val_t = test_source[:, t, :]
                y_val_t = test_target[:, :, t]
                raw_t = run_eval(
                    model_factory, X_t, y_t, X_val_t, y_val_t, scoring_funcs,
                )
            per_bin_raw.append(raw_t)

        raw: Dict[str, np.ndarray] = {}
        score_keys = [k for k in per_bin_raw[0].keys(
        ) if k not in ('coef', 'intercept')]
        for name in score_keys:
            stacked = np.stack([per_bin_raw[t][name]
                               for t in range(T_model)], axis=-1)
            raw[name] = stacked
        return raw


class Ridge3DKernelMetric(Ridge3DChunkedMetric):
    """GPU kernel ridge for 3D temporal targets.

    Drop-in for Ridge3DChunkedMetric on the train-test path: same
    ``(N, n_voxels, T)`` contract, same per-output Pearson/r2 scoring,
    same ``(n_voxels, T)`` raw output shape so the inherited ``compute``
    handles ceiling and median reduction unchanged. The solve is GPU
    kernel ridge with closed-form LOO per-target alpha (see
    ``GPUKernelRidgeCV``), which replaces sklearn ``RidgeCV``.

    The 3D target is flattened to ``(N, n_voxels * T)`` for the solve;
    K = X X^T is independent of output dim, and the per-output LOO-alpha
    search and predict cost are linear in the flat output count.

    Requires test_source / test_target. K-fold on GPU is not implemented
    (mirrors ``KernelRidgeMetric._compute_raw_gpu``); for k-fold use
    ``temporal_ridge``. Uses ``delays=[0]`` (no FIR) because TVSD-style
    targets are trial-structured, not continuous TR recordings.
    """

    def __init__(
        self,
        ceiling: Optional[float] = None,
        alpha_options: Optional[List[float]] = None,
        block_D: Optional[int] = None,
        fit_intercept: bool = True,
    ):
        super().__init__(ceiling=ceiling)
        if alpha_options is not None:
            self.alpha_options = alpha_options
        self.block_D = block_D
        self.fit_intercept = fit_intercept

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        from .gpu_kernel_ridge import GPUKernelRidgeCV
        import time

        assert target.ndim == 3, f"target must be (N, n_voxels, T); got {target.shape}"
        if test_source is None or test_target is None:
            raise NotImplementedError(
                "temporal_ridge_gpu requires test_source/test_target. "
                "K-fold CV on GPU is not implemented; use temporal_ridge."
            )

        if source.ndim > 2:
            source = source.reshape(source.shape[0], -1)
        if test_source.ndim > 2:
            test_source = test_source.reshape(test_source.shape[0], -1)

        N, n_voxels, T = target.shape
        N_test = test_target.shape[0]
        y_train = target.reshape(
            N, n_voxels * T).astype(np.float32, copy=False)
        y_test = test_target.reshape(
            N_test, n_voxels * T).astype(np.float32, copy=False)
        if source.dtype != np.float32:
            source = source.astype(np.float32, copy=False)
        if test_source.dtype != np.float32:
            test_source = test_source.astype(np.float32, copy=False)

        D = source.shape[1]
        block_D = self.block_D if self.block_D is not None else (
            8192 if D > 8192 else None)
        print(
            f"[Ridge3DKernel] N_train={N}, N_test={N_test}, D={D}, "
            f"V={n_voxels}, T={T}, flat_outputs={n_voxels * T}, block_D={block_D}",
            flush=True,
        )

        t0 = time.time()
        gpu = GPUKernelRidgeCV(
            alphas=self.alpha_options,
            block_D=block_D,
            fit_intercept=self.fit_intercept,
            delays=[0],
        )
        gpu.fit(source, y_train)
        print(
            f"[Ridge3DKernel] fit done in {time.time() - t0:.1f}s", flush=True)
        u, c = np.unique(gpu.alpha_, return_counts=True)
        print("[Ridge3DKernel] per-output alpha: " +
              ", ".join(f"{a:.0e}:{ct}" for a, ct in zip(u, c)),
              flush=True)

        t0 = time.time()
        preds = gpu.predict(test_source)
        print(
            f"[Ridge3DKernel] predict done in {time.time() - t0:.1f}s", flush=True)
        gpu.free()

        scoring = {
            "pearson": np.array([
                pearson_correlation_scorer(y_test[:, i], preds[:, i])
                for i in range(y_test.shape[1])
            ]),
            "r2": np.array([
                r2_score(y_test[:, i], preds[:, i])
                for i in range(y_test.shape[1])
            ]),
        }
        return {name: scores.reshape(n_voxels, T) for name, scores in scoring.items()}


class InverseRidgeChunkedMetric(RidgeMetric):
    def __init__(
        self,
        ceiling: Optional[float] = None,
        chunk_size: int = 20000,
    ):
        super().__init__(ceiling=ceiling)
        self.chunk_size = chunk_size

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Inverse mapping: use 'target' as features to predict 'source'.
        Flattens any 3D inputs into 2D.
        """
        # Flatten 3D arrays into 2D
        if source.ndim > 2:
            N = source.shape[0]
            source = source.reshape(N, -1)
        if target.ndim > 2:
            N = target.shape[0]
            target = target.reshape(N, -1)
        if test_source is not None and test_source.ndim > 2:
            N_test = test_source.shape[0]
            test_source = test_source.reshape(N_test, -1)
        if test_target is not None and test_target.ndim > 2:
            N_test = test_target.shape[0]
            test_target = test_target.reshape(N_test, -1)

        chunk_size = target.shape[1]
        # Define scoring functions per response dimension
        scoring_funcs = {
            "pearson": lambda y_true, y_pred: np.array([
                pearson_correlation_scorer(y_true[:, i], y_pred[:, i])
                for i in range(y_true.shape[1])
            ]),
            "r2": lambda y_true, y_pred: np.array([
                r2_score(y_true[:, i], y_pred[:, i])
                for i in range(y_true.shape[1])
            ]),
        }

        # Model factory: per-target alpha tuning
        def model_factory():
            return RidgeCV(
                alphas=self.alpha_options,
                store_cv_results=False,
                alpha_per_target=True,
            )

        # No held-out test set: run k-fold CV
        if test_target is None:
            # Features=X=target, Responses=y=source
            return run_kfold_cv_chunked(
                model_factory,
                target,
                source,
                scoring_funcs,
                self.chunk_size,
                stratify_on=stratify_on,
            )

        # Held-out evaluation mode
        # test_target: features for test, test_source: responses for test
        return run_eval_chunked(
            model_factory,
            target,
            source,
            test_target,
            test_source,
            scoring_funcs,
            self.chunk_size,
        )

    def apply_ceiling(self, scores: np.ndarray,
                      key: Optional[str] = None) -> np.ndarray:
        return scores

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

        processed_scores = {}
        for key, value in raw_scores.items():
            unceiled_median_scores = (
                np.median(value, axis=1)
                if value.ndim > 1
                else value
            )
            final_unceiled_score = np.mean(unceiled_median_scores)

            if key not in ['preds', 'targets'] and 'trial_based_raw_' not in key:
                processed_scores.update({
                    f"raw_{key}": value,
                    f"median_{key}": unceiled_median_scores,
                    f"final_{key}": final_unceiled_score,
                })
            else:
                processed_scores.update({
                    f"raw_{key}": value,
                })

        return processed_scores
