from benchmarks.behavioral import PairAccuracyBenchmark
from data.IntPhys2 import IntPhys2StimulusSet
from benchmarks import BENCHMARK_REGISTRY


class IntPhys2(PairAccuracyBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 4):
        super().__init__(
            stimulus_train_class=IntPhys2StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["IntPhys2"] = IntPhys2
