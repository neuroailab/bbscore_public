from benchmarks.BBS import BenchmarkScore
from data.Vinken2025 import (
    Vinken2025StimulusTrainSet,
    Vinken2025StimulusTestSet,
    Vinken2025AssemblyV1,
    Vinken2025AssemblyCIT,
    Vinken2025AssemblyAIT,
)
from benchmarks import BENCHMARK_REGISTRY


class Vinken2025_V1(BenchmarkScore):
    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=Vinken2025StimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=Vinken2025StimulusTestSet,
            assembly_class=Vinken2025AssemblyV1,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["Vinken2025_V1"] = Vinken2025_V1


class Vinken2025_cIT(BenchmarkScore):
    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=Vinken2025StimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=Vinken2025StimulusTestSet,
            assembly_class=Vinken2025AssemblyCIT,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["Vinken2025_cIT"] = Vinken2025_cIT


class Vinken2025_aIT(BenchmarkScore):
    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=Vinken2025StimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=Vinken2025StimulusTestSet,
            assembly_class=Vinken2025AssemblyAIT,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["Vinken2025_aIT"] = Vinken2025_aIT
