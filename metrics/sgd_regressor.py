from typing import List, Optional, Dict, Union
import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

from .base import BaseMetric
from .utils import run_kfold_cv, run_eval, pearson_correlation_scorer


class SGDMetric(BaseMetric):
    """
    Metric using SGDRegressor with hyperparameter tuning over alpha
    via GridSearchCV, including early stopping and adaptive learning rate.
    Supports evaluation on a held-out test set when provided.
    """

    def __init__(
        self,
        alpha_options: List[float] = [
            1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
        ceiling: Optional[float] = None,
        learning_rate: str = "adaptive",
        eta0: float = 0.001,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 5,
        tol: float = 1e-4,
        average: bool = True,
        max_iter: int = 10000,
        random_state: int = 42,
        cv_folds: int = 5,
        scoring: str = "r2",
        n_jobs: int = -1,
    ):
        super().__init__(ceiling)
        self.alpha_options = alpha_options
        self.sgd_params = {
            "penalty": 'l2',
            "learning_rate": learning_rate,
            "eta0": eta0,
            "early_stopping": True,
            "validation_fraction": validation_fraction,
            "n_iter_no_change": n_iter_no_change,
            "tol": tol,
            "average": average,
            "max_iter": max_iter,
            "random_state": random_state,
        }
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.n_jobs = n_jobs

    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: np.ndarray,
        test_target: np.ndarray,
        stratify_on: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        # Ensure evaluation set is provided
        assert test_source is not None and test_target is not None, \
            "test_source and test_target must be provided for evaluation"

        # Flatten higher dims if necessary
        if source.ndim > 2:
            source = source.reshape(source.shape[0], -1)
            if test_source.ndim > 2:
                test_source = test_source.reshape(test_source.shape[0], -1)

        # Define scoring functions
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
        # Build pipeline with scaling + SGD
        base_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("sgd", SGDRegressor(**self.sgd_params)),
        ])
        # Parameter grid for alpha
        param_grid = {"sgd__alpha": self.alpha_options}

        # Factory returns a GridSearchCV instance
        def model_factory():
            return GridSearchCV(
                estimator=base_pipeline,
                param_grid=param_grid,
                scoring=self.scoring,
                cv=self.cv_folds,
                n_jobs=self.n_jobs,
                refit=True,
            )

        # Use run_eval for held-out test evaluation
        return run_eval(
            model_factory,
            source,
            target,
            test_source,
            test_target,
            scoring_funcs,
        )

    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: np.ndarray,
        test_target: np.ndarray,
        stratify_on: np.ndarray,
    ) -> Dict[str, Union[np.ndarray, float]]:
        raw_results = self.compute_raw(
            source, target, test_source, test_target, stratify_on
        )
        processed: Dict[str, Union[np.ndarray, float]] = {}
        for key, value in raw_results.items():
            ceiled = self.apply_ceiling(value, key)
            median_un = np.median(value, axis=1) if value.ndim > 1 else value
            median_ce = np.median(
                ceiled, axis=1) if ceiled.ndim > 1 else ceiled
            processed[f"raw_{key}"] = value
            processed[f"ceiled_{key}"] = ceiled
            processed[f"median_unceiled_{key}"] = median_un
            processed[f"median_ceiled_{key}"] = median_ce
            processed[f"final_unceiled_{key}"] = float(np.mean(median_un))
            processed[f"final_ceiled_{key}"] = float(np.mean(median_ce))
        return processed
