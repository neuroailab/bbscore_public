from benchmarks.behavioral import ImageNetTransferBenchmark
from data.ImageNetReadout import ImageNetReadoutStimulusSet
from data.ModelVsHuman import ModelVsHumanStimulusSet
from benchmarks import BENCHMARK_REGISTRY


class ModelVsHuman(ImageNetTransferBenchmark):
    TRANSFER = 'model_vs_human'
    CLASS_COLUMN = 'category'

    def __init__(self, model_identifier, layer_name, debug: bool = False,
                 batch_size: int = 32):
        super().__init__(
            stimulus_train_class=ImageNetReadoutStimulusSet,
            stimulus_test_class=ModelVsHumanStimulusSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            debug=debug,
            batch_size=batch_size,
        )

    def metric_settings(self) -> dict:
        settings = super().metric_settings()
        rows = self.stimulus_test.rows
        settings.update(subsets=rows['subset'].tolist(),
                        textures=rows['texture'].tolist(),
                        people=self.stimulus_test.people())
        return settings


BENCHMARK_REGISTRY["ModelVsHuman"] = ModelVsHuman
