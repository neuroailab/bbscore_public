from benchmarks.BBS_online import OnlineBenchmarkScore
from benchmarks.BBS import BenchmarkScore
from data.ImageNet2012 import (
    ImageNetTrain,
    AugmentedImageNetTrain,
    ImageNetValidation,
)
from benchmarks import BENCHMARK_REGISTRY


class ImageNet2012(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=ImageNetTrain,
            stimulus_test_class=ImageNetValidation,
            model_identifier=model_identifier,
            layer_name=layer_name,
            batch_size=batch_size,
            num_workers=16,
            debug=debug,
        )


BENCHMARK_REGISTRY["ImageNet2012"] = ImageNet2012


class AugmentedImageNet2012(OnlineBenchmarkScore):
    def __init__(self, model_identifier: str, layer_name: str, debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=(AugmentedImageNetTrain, ImageNetTrain),
            model_identifier=model_identifier,
            layer_name=layer_name,
            num_classes=1000,
            stimulus_test_class=ImageNetValidation,
            dataloader_batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["AugmentedImageNet2012"] = AugmentedImageNet2012
