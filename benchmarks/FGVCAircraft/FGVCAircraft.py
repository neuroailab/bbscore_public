from benchmarks.behavioral import PhotoClassBenchmark
from data.FGVCAircraft import (
    FGVCAircraftStimulusTrainSet,
    FGVCAircraftStimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class FGVCAircraft(PhotoClassBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=FGVCAircraftStimulusTrainSet,
            stimulus_test_class=FGVCAircraftStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["FGVCAircraft"] = FGVCAircraft
