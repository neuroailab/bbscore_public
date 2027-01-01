from benchmarks.behavioral import PhotoClassBenchmark
from data.VTAB import (
    VTABNaturalStimulusTrainSet,
    VTABNaturalStimulusTestSet,
    VTABSpecializedStimulusTrainSet,
    VTABSpecializedStimulusTestSet,
    VTABStructuredStimulusTrainSet,
    VTABStructuredStimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class VTABNatural(PhotoClassBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=VTABNaturalStimulusTrainSet,
            stimulus_test_class=VTABNaturalStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


class VTABSpecialized(PhotoClassBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=VTABSpecializedStimulusTrainSet,
            stimulus_test_class=VTABSpecializedStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


class VTABStructured(PhotoClassBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=VTABStructuredStimulusTrainSet,
            stimulus_test_class=VTABStructuredStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["VTABNatural"] = VTABNatural
BENCHMARK_REGISTRY["VTABSpecialized"] = VTABSpecialized
BENCHMARK_REGISTRY["VTABStructured"] = VTABStructured
