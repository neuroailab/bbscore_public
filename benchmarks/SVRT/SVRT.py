from benchmarks.behavioral import PhotoClassBenchmark
from data.SVRT import (
    SVRTStimulusTrainSet,
    SVRTStimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class SVRT(PhotoClassBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=SVRTStimulusTrainSet,
            stimulus_test_class=SVRTStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["SVRT"] = SVRT
