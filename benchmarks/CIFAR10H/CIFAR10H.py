from benchmarks.behavioral import PhotoClassBenchmark
from data.CIFAR10H import (
    CIFAR10HStimulusTrainSet,
    CIFAR10HStimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class CIFAR10H(PhotoClassBenchmark):
    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=CIFAR10HStimulusTrainSet,
            stimulus_test_class=CIFAR10HStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )


BENCHMARK_REGISTRY["CIFAR10H"] = CIFAR10H
