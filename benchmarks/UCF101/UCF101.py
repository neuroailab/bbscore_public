from benchmarks.behavioral import ActionBenchmark
from data.UCF101 import UCF101StimulusSet
from benchmarks import BENCHMARK_REGISTRY


class UCF101(ActionBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 4):
        super().__init__(
            stimulus_train_class=UCF101StimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["UCF101"] = UCF101
