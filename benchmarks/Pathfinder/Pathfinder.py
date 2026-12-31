from benchmarks.behavioral import LargeReadoutBenchmark
from data.Pathfinder import (
    Pathfinder14StimulusTrainSet,
    Pathfinder14StimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class Pathfinder14(LargeReadoutBenchmark):
    KIND = 'class'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=Pathfinder14StimulusTrainSet,
            stimulus_test_class=Pathfinder14StimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["Pathfinder14"] = Pathfinder14
