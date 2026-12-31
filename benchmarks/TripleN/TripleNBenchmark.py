from benchmarks import BENCHMARK_REGISTRY
from benchmarks.BBS import BenchmarkScore
from data.TripleN import (
    TripleNStimulusSet,
    TripleNAssemblyV1,
    TripleNAssemblyV2,
    TripleNAssemblyV4,
    TripleNAssemblyIT,
)

# No test stimulus set: the 1,000 images are scored by 10-fold
# cross-validation, with the same folds as the NSD Shared benchmarks.


class TripleNV1(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TripleNStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=TripleNAssemblyV1,
            batch_size=batch_size,
            num_workers=8,
            debug=debug
        )


BENCHMARK_REGISTRY["TripleNV1"] = TripleNV1


class TripleNV2(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TripleNStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=TripleNAssemblyV2,
            batch_size=batch_size,
            num_workers=8,
            debug=debug
        )


BENCHMARK_REGISTRY["TripleNV2"] = TripleNV2


class TripleNV4(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TripleNStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=TripleNAssemblyV4,
            batch_size=batch_size,
            num_workers=8,
            debug=debug
        )


BENCHMARK_REGISTRY["TripleNV4"] = TripleNV4


class TripleNIT(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TripleNStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            assembly_class=TripleNAssemblyIT,
            batch_size=batch_size,
            num_workers=8,
            debug=debug
        )


BENCHMARK_REGISTRY["TripleNIT"] = TripleNIT
