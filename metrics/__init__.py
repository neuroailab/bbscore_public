from .base import BaseMetric
from .base_online import OnlineMetric
from .behavioral_classifier import BehavioralRegressionMetric, TorchBehavioralRegressionMetric
from .ridge import RidgeMetric, TorchRidgeMetric, RidgeChunkedMetric, Ridge3DChunkedMetric, Ridge3DPerBinMetric, Ridge3DKernelMetric, InverseRidgeChunkedMetric
from .ridge import RidgeAutoMetric, TorchLassoMetric, TorchElasticMetric, TorchWoodburyMetric, TorchBlockMetric
from .kernel_ridge import KernelRidgeMetric, InverseKernelRidgeMetric
from .macaque import RidgeExperimentsMetric
from .pls import PLSMetric
from .bidirectional import BidirectionalMappingMetric
from .one_to_one import OneToOneMappingMetric
from .soft_matching import SoftMatchingMetric
from .soft_matching_pairwise import PairwiseSoftMatchingMetric
from .soft_matching_fullsum import FullSumSoftMatchingMetric
from .semi_matching import SemiMatchingMetric
from .sgd_regressor import SGDMetric
from .rsa import RSAMetric, TemporalRSAMetric, RepetitionRSAMetric, DynamicRSAMetric, TemporalRepetitionRSAMetric
from .cka import CKAMetric
from .versa import VeRSAMetric
from .effective_dim import EffectiveDimMetric
from .online_mappers import OnlineLinearClassifier, OnlineLinearRegressor
from .online_mappers import OnlineTransformerClassifier, OnlineTransformerRegressor, OnlineNeuralTransformerRegressor
from .online_mappers import OnlineAttentionRegressor, OnlineClosedFormRidge
from .orientation_selectivity import OrientationSelectivity
from .physion import OnlinePhysionContactDetection, OnlinePhysionContactPrediction, OnlinePhysionPlacementDetection, OnlinePhysionPlacementPrediction
from .dual_ridge import DualRidgeClassifier, DualRidgeCVClassifier, DualRidgePairAccuracy, DualRidgeRatingCorrelation
from .dual_ridge import NumerosityComparison, OddOneOut
from .dual_ridge_large import DualRidgeLargeReadout
from .imagenet_transfer import ImageNetReadoutTransfer
from .physion_dual_ridge import PhysionContactDetectionDualRidge, PhysionContactPredictionDualRidge
from .physion_dual_ridge import PhysionPlacementDetectionDualRidge, PhysionPlacementPredictionDualRidge


METRICS = {
    "ridge": RidgeMetric,
    "torch_ridge": TorchRidgeMetric,
    "torch_lasso": TorchLassoMetric,
    "torch_elastic": TorchElasticMetric,
    "torch_woodbury_ridge": TorchWoodburyMetric,
    "torch_block_ridge": TorchBlockMetric,
    "torch_diagonal_ridge": RidgeExperimentsMetric,
    "chunked_ridge": RidgeChunkedMetric,
    "ridge_auto": RidgeAutoMetric,
    "pls": PLSMetric,
    "bidirectional": BidirectionalMappingMetric,
    "one_to_one": OneToOneMappingMetric,
    "soft_matching": SoftMatchingMetric,
    "soft_matching_pairwise": PairwiseSoftMatchingMetric,
    "soft_matching_fullsum": FullSumSoftMatchingMetric,
    "semi_matching": SemiMatchingMetric,
    "rsa": RSAMetric,
    "temporal_rsa": TemporalRSAMetric,
    "repetition_rsa": RepetitionRSAMetric,
    "dynamic_rsa": DynamicRSAMetric,
    "temporal_repetition_rsa": TemporalRepetitionRSAMetric,
    "versa": VeRSAMetric,
    "behavioral_regression": BehavioralRegressionMetric,
    "torch_behavioral_regression": TorchBehavioralRegressionMetric,
    "temporal_ridge": Ridge3DChunkedMetric,
    "temporal_ridge_paired": Ridge3DPerBinMetric,
    "temporal_ridge_gpu": Ridge3DKernelMetric,
    "inverse_ridge": InverseRidgeChunkedMetric,
    "sgd_regressor": SGDMetric,
    "kernel_ridge": KernelRidgeMetric,
    "inverse_kernel_ridge": InverseKernelRidgeMetric,
    "effective_dim": EffectiveDimMetric,
    "cka": CKAMetric,

    # online metrics
    "online_linear_classifier": OnlineLinearClassifier,
    "online_linear_regressor": OnlineLinearRegressor,
    "online_transformer_classifier": OnlineTransformerClassifier,
    "online_transformer_regressor": OnlineTransformerRegressor,
    "online_neural_transformer": OnlineNeuralTransformerRegressor,
    "online_attention_regressor": OnlineAttentionRegressor,
    "online_closed_form_ridge": OnlineClosedFormRidge,
    "physion_placement_prediction": OnlinePhysionPlacementPrediction,
    "physion_placement_detection": OnlinePhysionPlacementDetection,
    "physion_contact_prediction": OnlinePhysionContactPrediction,
    "physion_contact_detection": OnlinePhysionContactDetection,
    # topographic metrics
    "orientation_selectivity": OrientationSelectivity,
    # behavioral metrics (dual ridge readouts of one layer)
    "dual_ridge_classifier": DualRidgeClassifier,
    "dual_ridge_cv_classifier": DualRidgeCVClassifier,
    "dual_ridge_pair_accuracy": DualRidgePairAccuracy,
    "dual_ridge_rating_correlation": DualRidgeRatingCorrelation,
    "dual_ridge_large_readout": DualRidgeLargeReadout,
    "numerosity_comparison": NumerosityComparison,
    "odd_one_out": OddOneOut,
    "imagenet_readout_transfer": ImageNetReadoutTransfer,
    "physion_contact_detection_dual_ridge": PhysionContactDetectionDualRidge,
    "physion_contact_prediction_dual_ridge": PhysionContactPredictionDualRidge,
    "physion_placement_detection_dual_ridge": PhysionPlacementDetectionDualRidge,
    "physion_placement_prediction_dual_ridge": PhysionPlacementPredictionDualRidge,
}


# ---------------------------------------------------------------------------
# Metric-Benchmark Compatibility
# ---------------------------------------------------------------------------
# Groups of metrics by the type of analysis they perform.
METRIC_GROUPS = {
    "offline_regression": [
        "ridge", "torch_ridge", "torch_lasso", "torch_elastic",
        "torch_woodbury_ridge", "torch_block_ridge", "torch_diagonal_ridge",
        "chunked_ridge", "ridge_auto", "pls", "temporal_ridge",
        "temporal_ridge_paired", "temporal_ridge_gpu", "inverse_ridge",
        "sgd_regressor", "kernel_ridge", "inverse_kernel_ridge",
        "behavioral_regression", "torch_behavioral_regression",
    ],
    "offline_similarity": [
        "rsa", "temporal_rsa", "repetition_rsa", "dynamic_rsa",
        "temporal_repetition_rsa", "versa", "cka", "effective_dim",
        "bidirectional", "one_to_one", "soft_matching",
        "soft_matching_pairwise", "soft_matching_fullsum", "semi_matching",
    ],
    "online_regression": [
        "online_linear_regressor", "online_transformer_regressor",
        "online_neural_transformer", "online_attention_regressor",
        "online_closed_form_ridge",
    ],
    "online_classification": [
        "online_linear_classifier", "online_transformer_classifier",
    ],
    "physion_contact": [
        "physion_contact_prediction", "physion_contact_detection",
    ],
    "physion_placement": [
        "physion_placement_prediction", "physion_placement_detection",
    ],
    "topographic": [
        "orientation_selectivity",
    ],
    # Behavioral benchmarks: each is scored with one metric.
    "class_readout": ["dual_ridge_classifier"],
    "pair_accuracy": ["dual_ridge_pair_accuracy"],
    "rating_correlation": ["dual_ridge_rating_correlation"],
    "cv_readout": ["dual_ridge_cv_classifier"],
    "large_readout": ["dual_ridge_large_readout"],
    "numerosity": ["numerosity_comparison"],
    "odd_one_out": ["odd_one_out"],
    "imagenet_transfer": ["imagenet_readout_transfer"],
    "physion_contact_dual_ridge": [
        "physion_contact_detection_dual_ridge",
        "physion_contact_prediction_dual_ridge",
    ],
    "physion_placement_dual_ridge": [
        "physion_placement_detection_dual_ridge",
        "physion_placement_prediction_dual_ridge",
    ],
    # TR-level benchmarks are standalone classes with their own GroupKFold
    # ridge regression (sklearn RidgeCV). They do NOT use the registry's
    # "temporal_ridge" (Ridge3DChunkedMetric), which expects 3D chunked
    # features from the standard BenchmarkScore pipeline.
    "tr_level": [
        "ridge", "temporal_rsa",
    ],
}

# Maps benchmark name prefixes to their compatible metric groups.
# Checked in order; first matching prefix wins.
_BENCHMARK_METRIC_MAP = [
    # TR-level LeBel (must be before generic LeBel)
    ("LeBel2023AudioTR",  ["tr_level"]),
    ("LeBel2023TR",       ["tr_level"]),
    # Audio average LeBel (must be before generic LeBel)
    ("LeBel2023Audio",    ["offline_regression", "offline_similarity"]),
    # Online TVSD Markov benchmarks (must be before generic TVSD)
    ("TVSD_Online",       ["online_regression"]),
    # Offline neural benchmarks
    ("NSD",               ["offline_regression", "offline_similarity"]),
    ("TVSD",              ["offline_regression", "offline_similarity"]),
    ("BMD",               ["offline_regression", "offline_similarity"]),
    ("LeBel2023",         ["offline_regression", "offline_similarity"]),
    ("V1",                ["offline_regression", "offline_similarity",
                           "topographic"]),
    ("PhysionContact",    ["offline_regression", "offline_similarity",
                           "physion_contact_dual_ridge"]),
    ("PhysionPlacement",  ["offline_regression", "offline_similarity",
                           "physion_placement_dual_ridge"]),
    ("PhysionIntraContact", ["offline_regression", "offline_similarity",
                             "physion_contact_dual_ridge"]),
    ("PhysionIntraPlacement", ["offline_regression", "offline_similarity",
                               "physion_placement_dual_ridge"]),
    # Online benchmarks
    ("OnlineTVSD",        ["online_regression"]),
    ("OnlinePhysionContact",    ["online_classification",
                                 "physion_contact"]),
    ("OnlinePhysionIntraContact", ["online_classification",
                                   "physion_contact"]),
    ("OnlinePhysionPlacement",  ["online_classification",
                                 "physion_placement"]),
    ("OnlinePhysionIntraPlacement", ["online_classification",
                                     "physion_placement"]),
    # Behavioral benchmarks (SSV2Classification must be before SSV2)
    ("SSV2Classification", ["class_readout"]),
    ("HMDB51",            ["class_readout"]),
    ("UCF101",            ["class_readout"]),
    ("Diving48",          ["class_readout"]),
    ("IntPhys2",          ["pair_accuracy"]),
    ("GRASP",             ["pair_accuracy"]),
    ("McMahon2023SocialActions", ["rating_correlation"]),
    ("VTAB",              ["class_readout"]),
    ("CIFAR10H",          ["class_readout"]),
    ("FGVCAircraft",      ["class_readout"]),
    ("SVRT",              ["class_readout"]),
    ("FMD",               ["cv_readout"]),
    ("Pathfinder14",      ["large_readout"]),
    ("LaMem",             ["large_readout"]),
    ("IRAVEN",            ["large_readout"]),
    ("Cheng2023Numerosity", ["numerosity"]),
    ("THINGSOddOneOut",   ["odd_one_out"]),
    ("ObjectNet",         ["imagenet_transfer"]),
    ("ModelVsHuman",      ["imagenet_transfer"]),
    ("SSV2",              ["online_classification"]),
    ("AugmentedSSV2",     ["online_classification"]),
]


def get_compatible_metrics(benchmark_name):
    """Return list of compatible metric names for a given benchmark.

    Args:
        benchmark_name: Name of the benchmark (e.g. 'NSDV1Shared').

    Returns:
        List of metric name strings, or None if benchmark is unknown.
    """
    for prefix, groups in _BENCHMARK_METRIC_MAP:
        if benchmark_name.startswith(prefix):
            compatible = []
            for g in groups:
                compatible.extend(METRIC_GROUPS.get(g, []))
            return list(dict.fromkeys(compatible))  # dedupe, keep order
    return None


def validate_metric_benchmark(metric_name, benchmark_name):
    """Check if a metric is compatible with a benchmark.

    Returns:
        True if compatible or unknown benchmark, False if incompatible.
    """
    compatible = get_compatible_metrics(benchmark_name)
    if compatible is None:
        return True  # unknown benchmark — don't block
    return metric_name in compatible


__all__ = ["BaseMetric", "OnlineMetric", "METRICS",
           "get_compatible_metrics", "validate_metric_benchmark"]
