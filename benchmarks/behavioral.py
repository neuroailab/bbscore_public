"""Shared code of the behavioral benchmarks.

A behavioral benchmark reads out one layer with a ridge metric of
metrics/dual_ridge.py. Settings that come from the stimulus set (splits,
scenes, task groups) are passed to the metric through metric_params.

Those metrics keep every feature column and read video features as one
row per frame (see FullFeatureMetric): --use-ridge-smart-memory is
ignored, and memmapped features that would pass BBS_FEATURE_MEMMAP_CAP_GB
stop the run instead of being subsampled.
"""
from benchmarks.BBS import BenchmarkScore


class BehavioralBenchmark(BenchmarkScore):
    """BenchmarkScore for one behavioral stimulus set.

    A subclass sets METRIC, the metric it is scored with, and may override
    metric_settings() to pass that metric settings from the stimulus set.
    """

    METRIC = ''

    def __init__(self, stimulus_train_class, model_identifier, layer_name,
                 stimulus_test_class=None, debug: bool = False,
                 batch_size: int = 4, num_workers: int = 16):
        super().__init__(
            stimulus_train_class=stimulus_train_class,
            stimulus_test_class=stimulus_test_class,
            model_identifier=model_identifier,
            layer_name=layer_name,
            batch_size=batch_size,
            num_workers=num_workers,
            debug=debug,
        )
        self.metric_params.setdefault(self.METRIC, {}).update(
            self.metric_settings())

    def metric_settings(self) -> dict:
        """Settings of METRIC that come from the stimulus set."""
        return {}


class PairAccuracyBenchmark(BehavioralBenchmark):
    """Possible versus impossible videos (IntPhys 2, GRASP)."""

    METRIC = 'dual_ridge_pair_accuracy'

    def metric_settings(self) -> dict:
        rows = self.stimulus_train.rows
        return {'scenes': rows['scene'].tolist(),
                'conditions': rows['condition'].tolist(),
                'pairs': rows['pair'].tolist()}


class ActionBenchmark(BehavioralBenchmark):
    """Action classes, scored on each official split of the set."""

    METRIC = 'dual_ridge_classifier'

    def metric_settings(self) -> dict:
        return {'splits': self.stimulus_train.splits, 'video': True}


class PhotoClassBenchmark(BehavioralBenchmark):
    """Photo classes with a fixed validation split.

    Each task of the set (the rows' 'task' column) is fitted and scored
    on its own.
    """

    METRIC = 'dual_ridge_classifier'

    def metric_settings(self) -> dict:
        return {'val_index': self.stimulus_train.val_index(),
                'groups': self.stimulus_train.rows['task'].tolist(),
                'test_groups': self.stimulus_test.rows['task'].tolist()}


class LargeReadoutBenchmark(BehavioralBenchmark):
    """Large photo sets with a fixed validation split (KIND: see
    metrics/dual_ridge_large.py)."""

    METRIC = 'dual_ridge_large_readout'
    KIND = 'class'

    def metric_settings(self) -> dict:
        return {'val_index': self.stimulus_train.val_index(),
                'kind': self.KIND}


class ImageNetTransferBenchmark(BehavioralBenchmark):
    """An ImageNet class readout, scored on another photo set."""

    METRIC = 'imagenet_readout_transfer'
    TRANSFER = ''
    CLASS_COLUMN = ''

    def metric_settings(self) -> dict:
        rows = self.stimulus_test.rows
        return {'val_index': self.stimulus_train.val_index(),
                'transfer': self.TRANSFER,
                'imagenet_classes': rows['imnet_idx'].tolist(),
                'classes': rows[self.CLASS_COLUMN].tolist()}
