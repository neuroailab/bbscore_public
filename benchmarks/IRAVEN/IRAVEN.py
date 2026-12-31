from benchmarks.behavioral import LargeReadoutBenchmark
from data.IRAVEN import (
    IRAVENStimulusTrainSet,
    IRAVENStimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class IRAVEN(LargeReadoutBenchmark):
    KIND = 'choice'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=IRAVENStimulusTrainSet,
            stimulus_test_class=IRAVENStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )

    def metric_settings(self) -> dict:
        settings = super().metric_settings()
        test_items = self.stimulus_test.rows['item']
        settings.update(
            items=self.stimulus_train.rows['item'].tolist(),
            test_items=test_items.tolist(),
            test_groups=test_items.str.split('/').str[0].tolist())
        return settings


BENCHMARK_REGISTRY["IRAVEN"] = IRAVEN
