from benchmarks.BBS import BenchmarkScore
from data.MajajHong2015 import (
    MajajHong2015StimulusSet,
    MajajHong2015AssemblyV4,
    MajajHong2015AssemblyIT,
    MajajHong2015AssemblyV4WithRepetition,
    MajajHong2015AssemblyITWithRepetition,
)
from benchmarks import BENCHMARK_REGISTRY


class MajajHong2015V4(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=MajajHong2015StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=MajajHong2015AssemblyV4,
            batch_size=batch_size,
            num_workers=4,
            debug=debug
        )


BENCHMARK_REGISTRY["MajajHong2015V4"] = MajajHong2015V4


class MajajHong2015IT(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=MajajHong2015StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=MajajHong2015AssemblyIT,
            batch_size=batch_size,
            num_workers=4,
            debug=debug
        )


BENCHMARK_REGISTRY["MajajHong2015IT"] = MajajHong2015IT


class MajajHong2015V4WithRepetition(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=MajajHong2015StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=MajajHong2015AssemblyV4WithRepetition,
            batch_size=batch_size,
            num_workers=4,
            debug=debug
        )


BENCHMARK_REGISTRY["MajajHong2015V4WithRepetition"] = MajajHong2015V4WithRepetition


class MajajHong2015ITWithRepetition(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=MajajHong2015StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=MajajHong2015AssemblyITWithRepetition,
            batch_size=batch_size,
            num_workers=4,
            debug=debug
        )


BENCHMARK_REGISTRY["MajajHong2015ITWithRepetition"] = MajajHong2015ITWithRepetition
