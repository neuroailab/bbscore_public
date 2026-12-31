from benchmarks.behavioral import BehavioralBenchmark
from data.Cheng2023Numerosity import Cheng2023NumerosityStimulusSet
from benchmarks import BENCHMARK_REGISTRY


class Cheng2023Numerosity(BehavioralBenchmark):
    METRIC = 'numerosity_comparison'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=Cheng2023NumerosityStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )

    def metric_settings(self) -> dict:
        stimuli = self.stimulus_train
        return {'items': stimuli.items(),
                'picture_ids': stimuli.rows['md5'].tolist(),
                'count_datasets': ['ds3'],
                'count_pictures': stimuli.count_pictures()}


BENCHMARK_REGISTRY["Cheng2023Numerosity"] = Cheng2023Numerosity
