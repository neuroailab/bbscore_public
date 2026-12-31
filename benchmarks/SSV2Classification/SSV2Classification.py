from benchmarks.behavioral import ActionBenchmark
from data.SSV2Classification import SSV2ClassificationStimulusSet
from benchmarks import BENCHMARK_REGISTRY


class SSV2Classification(ActionBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 4):
        super().__init__(
            stimulus_train_class=SSV2ClassificationStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["SSV2Classification"] = SSV2Classification
