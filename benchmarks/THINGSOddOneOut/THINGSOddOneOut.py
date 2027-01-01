import numpy as np

from benchmarks.behavioral import BehavioralBenchmark
from data.THINGSOddOneOut import (
    TRIPLETS,
    THINGSOddOneOutStimulusSet
)
from benchmarks import BENCHMARK_REGISTRY


class THINGSOddOneOut(BehavioralBenchmark):
    METRIC = 'odd_one_out'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=THINGSOddOneOutStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )

    def metric_settings(self) -> dict:
        stimuli = self.stimulus_train
        train, val, test = (stimuli.triplets(name) for name in TRIPLETS)
        return {'triplets': np.concatenate([train, val]),
                'test_triplets': test}


BENCHMARK_REGISTRY["THINGSOddOneOut"] = THINGSOddOneOut
