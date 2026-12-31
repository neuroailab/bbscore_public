from benchmarks.BBS import BenchmarkScore
from data.NOD import (
    NODStimulusTrainSet,
    NODStimulusTestSet,
    NODAssemblyV1,
    NODAssemblyV2,
    NODAssemblyV3,
    NODAssemblyV4,
    NODAssemblyIT,
)
from benchmarks import BENCHMARK_REGISTRY


class NOD_V1(BenchmarkScore):
    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=NODStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=NODStimulusTestSet,
            assembly_class=NODAssemblyV1,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["NOD_V1"] = NOD_V1


class NOD_V2(BenchmarkScore):
    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=NODStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=NODStimulusTestSet,
            assembly_class=NODAssemblyV2,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["NOD_V2"] = NOD_V2


class NOD_V3(BenchmarkScore):
    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=NODStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=NODStimulusTestSet,
            assembly_class=NODAssemblyV3,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["NOD_V3"] = NOD_V3


class NOD_V4(BenchmarkScore):
    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=NODStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=NODStimulusTestSet,
            assembly_class=NODAssemblyV4,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["NOD_V4"] = NOD_V4


class NOD_IT(BenchmarkScore):
    def __init__(self, model_identifier, layer_name,
                 debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=NODStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=NODStimulusTestSet,
            assembly_class=NODAssemblyIT,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            debug=debug,
        )


BENCHMARK_REGISTRY["NOD_IT"] = NOD_IT
