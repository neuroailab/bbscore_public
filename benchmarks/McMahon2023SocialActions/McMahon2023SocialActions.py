from benchmarks.behavioral import BehavioralBenchmark
from data.McMahon2023SocialActions import (
    RATINGS,
    McMahon2023SocialActionsStimulusTrainSet,
    McMahon2023SocialActionsStimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class McMahon2023SocialActions(BehavioralBenchmark):
    METRIC = 'dual_ridge_rating_correlation'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 4):
        super().__init__(
            stimulus_train_class=McMahon2023SocialActionsStimulusTrainSet,
            stimulus_test_class=McMahon2023SocialActionsStimulusTestSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )

    def metric_settings(self) -> dict:
        return {'ratings': RATINGS, 'video': True}


BENCHMARK_REGISTRY["McMahon2023SocialActions"] = McMahon2023SocialActions
