from benchmarks.BBS import BenchmarkScore
from data.FreemanZiemba2013 import (
    FreemanZiemba2013StimulusSet,
    FreemanZiemba2013AssemblyV1,
    FreemanZiemba2013AssemblyV2,
    FreemanZiemba2013AssemblyV1WithRepetition,
    FreemanZiemba2013AssemblyV2WithRepetition,
)
from benchmarks import BENCHMARK_REGISTRY


class FreemanZiemba2013V1(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=FreemanZiemba2013StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=FreemanZiemba2013AssemblyV1,
            batch_size=batch_size,
            num_workers=4,
            debug=debug,
        )


BENCHMARK_REGISTRY["FreemanZiemba2013V1"] = FreemanZiemba2013V1


class FreemanZiemba2013V2(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=FreemanZiemba2013StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=FreemanZiemba2013AssemblyV2,
            batch_size=batch_size,
            num_workers=4,
            debug=debug,
        )


BENCHMARK_REGISTRY["FreemanZiemba2013V2"] = FreemanZiemba2013V2


class FreemanZiemba2013V1WithRepetition(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=FreemanZiemba2013StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=FreemanZiemba2013AssemblyV1WithRepetition,
            batch_size=batch_size,
            num_workers=4,
            debug=debug,
        )


BENCHMARK_REGISTRY["FreemanZiemba2013V1WithRepetition"] = FreemanZiemba2013V1WithRepetition


class FreemanZiemba2013V2WithRepetition(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=FreemanZiemba2013StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=FreemanZiemba2013AssemblyV2WithRepetition,
            batch_size=batch_size,
            num_workers=4,
            debug=debug,
        )


BENCHMARK_REGISTRY["FreemanZiemba2013V2WithRepetition"] = FreemanZiemba2013V2WithRepetition
