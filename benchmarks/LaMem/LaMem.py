from benchmarks.behavioral import LargeReadoutBenchmark
from data.LaMem import (
    LaMemStimulusTrainSet,
    LaMemStimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class LaMem(LargeReadoutBenchmark):
    KIND = 'regress'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=LaMemStimulusTrainSet,
            stimulus_test_class=LaMemStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["LaMem"] = LaMem
