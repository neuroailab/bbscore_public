from benchmarks.BBS import BenchmarkScore
from data.Alljoined1 import (
    Alljoined1StimulusTrainSet,
    Alljoined1StimulusTestSet,
    Alljoined1AssemblyAll,
    Alljoined1AssemblyTemporal,
)
from benchmarks import BENCHMARK_REGISTRY


class Alljoined1(BenchmarkScore):
    """EEG benchmark: 8 subjects × 63 channels, averaged across time."""

    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=Alljoined1StimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=Alljoined1StimulusTestSet,
            assembly_class=Alljoined1AssemblyAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["Alljoined1"] = Alljoined1


class Alljoined1Temporal(BenchmarkScore):
    """EEG benchmark: 8 subjects × 63 channels, temporal (for temporal ridge)."""

    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=Alljoined1StimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=Alljoined1StimulusTestSet,
            assembly_class=Alljoined1AssemblyTemporal,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["Alljoined1Temporal"] = Alljoined1Temporal
