from benchmarks.behavioral import ActionBenchmark
from data.HMDB51 import HMDB51StimulusSet
from benchmarks import BENCHMARK_REGISTRY


class HMDB51(ActionBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 4):
        super().__init__(
            stimulus_train_class=HMDB51StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["HMDB51"] = HMDB51
