from benchmarks.behavioral import ImageNetTransferBenchmark
from data.ImageNetReadout import ImageNetReadoutStimulusSet
from data.ObjectNet import ObjectNetStimulusSet
from benchmarks import BENCHMARK_REGISTRY


class ObjectNet(ImageNetTransferBenchmark):
    TRANSFER = 'objectnet'
    CLASS_COLUMN = 'class'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=ImageNetReadoutStimulusSet,
            stimulus_test_class=ObjectNetStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["ObjectNet"] = ObjectNet
