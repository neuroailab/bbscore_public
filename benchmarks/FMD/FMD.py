from benchmarks.behavioral import BehavioralBenchmark
from data.FMD import FMDStimulusSet
from benchmarks import BENCHMARK_REGISTRY


class FMD(BehavioralBenchmark):
    METRIC = 'dual_ridge_cv_classifier'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=FMDStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )

    def metric_settings(self) -> dict:
        return {'test_sets': self.stimulus_train.test_sets()}


BENCHMARK_REGISTRY["FMD"] = FMD
