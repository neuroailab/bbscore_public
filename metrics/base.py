import warnings
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Callable, Union
import numpy as np

from .utils import run_kfold_cv, pearson_correlation_scorer, ceiling_for


class BaseMetric(ABC):
    """Base class for all metrics.

    The ceiling is the reliability of the scored target (the bound on
    R^2). apply_ceiling converts it to the scale of each score key
    with utils.ceiling_for, using score_kinds. Keys with no kind get
    NaN ceiled values rather than a wrong number.
    """

    # Score key -> kind ("r2", "r" or "sb_r"). "pearson" comes from
    # pearson_correlation_scorer, so it is in Spearman-Brown form.
    score_kinds = {"pearson": "sb_r", "r2": "r2"}
    # True when one score pools all target units: the ceiling is then
    # the mean over units of the converted ceiling.
    pool_ceiling = False

    # Allow ceiling to be array
    def __init__(self, ceiling: Optional[np.ndarray] = None):
        self.ceiling = ceiling
        if self.ceiling is not None:
            # Ensure ceiling is a numpy array for element-wise operations
            self.ceiling = np.asarray(self.ceiling)
            # Replace zeros and very small values in ceiling to avoid division by zero
            self.ceiling[self.ceiling <= 1e-6] = 1e-6

    @abstractmethod
    def compute_raw(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Union[Dict[str, np.ndarray], float]:
        pass

    @abstractmethod
    def compute(
        self,
        source: np.ndarray,
        target: np.ndarray,
        test_source: Optional[np.ndarray] = None,
        test_target: Optional[np.ndarray] = None,
        stratify_on: Optional[np.ndarray] = None,
    ) -> Dict[str, Union[np.ndarray, float]]:
        pass

    def score_kind(self, key: Optional[str]) -> Optional[str]:
        """Kind of the score stored under key, or None if unknown."""
        return self.score_kinds.get(key)

    def apply_ceiling(self, scores: np.ndarray,
                      key: Optional[str] = None) -> np.ndarray:
        """Divide scores by the ceiling on the scale of key's kind."""
        if self.ceiling is None:
            return scores
        kind = self.score_kind(key)
        if kind is None:
            warnings.warn(
                f"{type(self).__name__}: no ceiling form for score "
                f"{key!r}; its ceiled values are NaN.")
            return np.full(np.shape(scores), np.nan)
        ceiling = ceiling_for(self.ceiling, kind)
        if self.pool_ceiling:
            ceiling = np.mean(ceiling)
        return scores / ceiling
