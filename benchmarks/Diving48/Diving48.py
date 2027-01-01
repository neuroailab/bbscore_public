from benchmarks.behavioral import ActionBenchmark
from data.Diving48 import Diving48StimulusSet
from benchmarks import BENCHMARK_REGISTRY


class Diving48(ActionBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 4):
        super().__init__(
            stimulus_train_class=Diving48StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["Diving48"] = Diving48
