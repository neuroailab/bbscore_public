"""Dual-form ridge readout for the eight Physion benchmarks.

Works with the offline Physion benchmarks (PhysionContactDetection, ...).
The features of each video are normalised frame by frame and kept
uncentred (frame_layer_norm). The kernel is centred on the training
videos, lam is picked on a validation tenth of the training set, and the
test videos are scored with that train-only fit (there is no refit).

Contact: one target column, 1 when the label is above 0.5. A video is
predicted to show contact when its output is above 0.5.
Placement: 256 cells of a 16 x 16 grid (label = row * 16 + col). The fit
uses blurred targets: a Gaussian patch of sigma 1 cell around the true
cell, summing to 1. The prediction is the highest cell. blur_sigma=0
gives plain one-hot targets.

Agreement with people uses the metrics of metrics/physion.py on the test
videos (Cohen's kappa for contact, a Chebyshev-distance accuracy for
placement).
"""
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import accuracy_score, f1_score

from .dual_ridge import (LAMBDAS, DualRidgeFit, FullFeatureMetric,
                         centre_kernel, frame_layer_norm, linear_kernel,
                         pick_lambda)
from .physion import (ModelHumanAccuracyChebyshev, ModelHumanCohenK,
                      ensure_physion_file)

GRID = 16


def blurred_targets(sigma: float, grid: int = GRID) -> np.ndarray:
    """Row c is the fit target for true cell c (cell = row * grid + col).

    Each row is a Gaussian patch of the given sigma (in cells) around the
    cell, normalised to sum 1. sigma=0 gives one-hot rows.
    """
    if sigma <= 0:
        return np.eye(grid * grid)
    row, col = np.divmod(np.arange(grid * grid), grid)
    d2 = ((row[:, None] - row[None, :]) ** 2
          + (col[:, None] - col[None, :]) ** 2)
    w = np.exp(-d2 / (2.0 * sigma ** 2))
    return w / w.sum(axis=1, keepdims=True)


def validation_split(labels: Sequence, test_size: float = 0.1,
                     random_state: int = 42):
    """The online benchmarks' train / validation split of a training set.

    Same as benchmarks.BBS_online.robust_train_val_split on a dataset
    with these labels, so the validation videos are the ones the stored
    scores used.
    """
    # Imported here: benchmarks imports metrics at load time.
    from benchmarks.BBS_online import robust_train_val_split

    class Labels:
        def __init__(self, values):
            self.labels = list(values)

        def __len__(self):
            return len(self.labels)

    train, val = robust_train_val_split(Labels(labels), test_size=test_size,
                                        random_state=random_state,
                                        verbose=False)
    return np.asarray(train), np.asarray(val)


def unpack_test_target(test_target):
    """Split test labels (video name, label, mean human response)."""
    names, labels, human = zip(*test_target)
    return (np.array(names), np.asarray(labels, dtype=np.float64),
            np.asarray(human, dtype=np.float64))


class PhysionDualRidge(FullFeatureMetric):
    """Ridge readout of one layer on a Physion benchmark.

    source, target: training videos and their labels, in dataset order.
    test_source, test_target: test videos and their labels, each label a
    tuple (video name, label, mean human response) as the Physion test
    sets give them.

    task: 'contact' or 'placement'.
    human_data_filename: the people's responses for these test videos
    (for example 'PhysionHumanContactDetection2024.nc'). None skips the
    comparison with people.
    val_index: positions of the validation videos in source. By default
    the online benchmarks' split (validation_split) is rebuilt from the
    training labels.

    The score reported first is the test accuracy ('gt_accuracy').
    """

    def __init__(self, task: str,
                 human_data_filename: Optional[str] = None,
                 blur_sigma: float = 1.0,
                 val_index: Optional[Sequence[int]] = None,
                 n_frames: Optional[int] = None,
                 lambdas: Sequence[float] = LAMBDAS,
                 ceiling: Optional[np.ndarray] = None):
        super().__init__(ceiling)
        if task not in ('contact', 'placement'):
            raise ValueError(f'Unknown task {task!r}.')
        self.task = task
        self.human_data_filename = human_data_filename
        self.blur_sigma = blur_sigma
        self.val_index = None if val_index is None else np.asarray(val_index)
        self.n_frames = n_frames
        self.lambdas = np.asarray(lambdas, dtype=np.float64)

    def classes(self, labels: np.ndarray) -> np.ndarray:
        """Contact: 1 when the label is above 0.5. Placement: the cell."""
        if self.task == 'contact':
            return (labels > 0.5).astype(np.int64)
        return labels.astype(np.int64)

    def decide(self, outputs: np.ndarray) -> np.ndarray:
        """Contact: output above 0.5. Placement: the highest cell."""
        if self.task == 'contact':
            return (outputs[:, 0] > 0.5).astype(np.int64)
        return outputs.argmax(axis=1)

    def fit_targets(self, y: np.ndarray) -> np.ndarray:
        if self.task == 'contact':
            return y[:, None].astype(np.float64)
        return blurred_targets(self.blur_sigma)[y]

    def compute_raw(self, source, target, test_source=None, test_target=None,
                    stratify_on=None) -> Dict:
        if test_source is None or test_target is None:
            raise ValueError('PhysionDualRidge needs test videos.')
        train_labels = np.asarray(target, dtype=np.float64).ravel()
        names, test_labels, human = unpack_test_target(test_target)
        n_fit = len(source)
        if self.val_index is None:
            train, val = validation_split(train_labels)
        else:
            val = self.val_index
            train = np.setdiff1d(np.arange(n_fit), val)
        test = n_fit + np.arange(len(test_source))

        K = linear_kernel(frame_layer_norm(source, self.n_frames),
                          frame_layer_norm(test_source, self.n_frames),
                          centre=False, chunk_size=65536)
        y_fit = self.classes(train_labels)
        fit = DualRidgeFit(centre_kernel(K, train), train,
                           self.fit_targets(y_fit[train]))
        val_path = [float(np.mean(self.decide(fit.predict(val, lam))
                                  == y_fit[val]))
                    for lam in self.lambdas]
        best = pick_lambda(val_path)
        lam = float(self.lambdas[best])
        outputs = fit.predict(test, lam)
        choice = self.decide(outputs)

        result = {'lam': lam, 'val_accuracy': val_path[best],
                  'val_path': np.array(val_path)}
        result.update(self.task_scores(names, test_labels, human, choice))
        result.update({'predictions': choice, 'outputs': outputs,
                       'stimulus': names, 'n_train': len(train),
                       'n_val': len(val), 'n_test': len(test)})
        return result

    def task_scores(self, names, labels, human, choice) -> Dict:
        """Accuracy against the true outcome and agreement with people."""
        y = self.classes(labels)
        scores = {'gt_accuracy': accuracy_score(y, choice)}
        people = None
        if self.human_data_filename:
            people = xr.load_dataset(
                ensure_physion_file(self.human_data_filename),
                engine='h5netcdf')
        if self.task == 'contact':
            scores['gt_f1_score'] = f1_score(y, choice, average='binary',
                                             zero_division=0)
            # Majority answer of the people on each video.
            y_human = (human > 0.5).astype(np.int64)
            scores['human_accuracy'] = accuracy_score(y_human, choice)
            scores['human_f1_score'] = f1_score(
                y_human, choice, average='binary', zero_division=0)
            if people is not None:
                table = pd.DataFrame({
                    'stimulus_id': names,
                    'choice': choice.astype(np.float32),
                    'label': labels.astype(np.float32)})
                kappa = ModelHumanCohenK()(table, people)
                scores['cohen_kappa'] = float(kappa['center'])
                scores['error'] = float(kappa.get('error', np.nan))
                scores['model_accuracy'] = float(
                    kappa.get('accuracy', np.nan))
                for scenario, value in zip(kappa.get('scenario', []),
                                           kappa.get('raw_values', [])):
                    scores[f'{scenario}_consistency'] = float(value)
        else:
            scores['gt_f1_score'] = f1_score(y, choice, average='macro',
                                             zero_division=0)
            if people is not None:
                table = pd.DataFrame({'stimulus_id': names,
                                      'choice': choice.astype(np.int64),
                                      'contacts': y})
                agreement = ModelHumanAccuracyChebyshev()(table, people)
                for key, value in agreement.items():
                    if key != 'center' and np.isscalar(value):
                        scores[key] = float(value)
                scores['score'] = float(agreement['center'])
        return scores

    def compute(self, source, target, test_source=None, test_target=None,
                stratify_on=None) -> Dict:
        # Task accuracy has no ceiling; scores are returned as they are.
        return self.compute_raw(source, target, test_source, test_target)


class PhysionContactDetectionDualRidge(PhysionDualRidge):
    def __init__(self, **kwargs):
        super().__init__(
            task='contact',
            human_data_filename='PhysionHumanContactDetection2024.nc',
            **kwargs)


class PhysionContactPredictionDualRidge(PhysionDualRidge):
    def __init__(self, **kwargs):
        super().__init__(
            task='contact',
            human_data_filename='PhysionHumanContactPrediction2024.nc',
            **kwargs)


class PhysionPlacementDetectionDualRidge(PhysionDualRidge):
    def __init__(self, **kwargs):
        super().__init__(
            task='placement',
            human_data_filename='PhysionHumanPlacementDetection2024.nc',
            **kwargs)


class PhysionPlacementPredictionDualRidge(PhysionDualRidge):
    def __init__(self, **kwargs):
        super().__init__(
            task='placement',
            human_data_filename='PhysionHumanPlacementPrediction2024.nc',
            **kwargs)
