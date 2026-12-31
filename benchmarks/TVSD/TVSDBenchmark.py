from benchmarks.BBS import BenchmarkScore, AssemblyBenchmarkScorer
from benchmarks.BBS_online import OnlineBenchmarkScore
from data.TVSD import (
    TVSDStimulusTrainSet,
    TVSDStimulusTestSet,
    TVSDRepeatedStimulusTestSet,
    TVSDAssemblyFull,
    TVSDAssemblyFull10msBins,
    TVSDRepeatedAssemblyFull,
    TVSDAssemblyV1,
    TVSDAssemblyV4,
    TVSDAssemblyIT,
    TVSDAssemblyV110msBins,
    TVSDAssemblyV410msBins,
    TVSDAssemblyIT10msBins,
    TVSDRepeatedAssemblyV1,
    TVSDRepeatedAssemblyV4,
    TVSDRepeatedAssemblyIT,
    TVSDAssemblyV1OneVsAll,
    TVSDAssemblyV4OneVsAll,
    TVSDAssemblyITOneVsAll,
    TVSDAssemblyFullOneVsAll,
    TVSDAssemblyFull10msBinsOneVsAll,
    TVSDAssemblyV110msBinsOneVsAll,
    TVSDAssemblyV410msBinsOneVsAll,
    TVSDAssemblyIT10msBinsOneVsAll,
    TVSDAssemblyMonkeyFV1,
    TVSDAssemblyMonkeyFV4,
    TVSDAssemblyMonkeyFIT,
    TVSDAssemblyMonkeyFFull,
    TVSDAssemblyMonkeyFV110msBins,
    TVSDAssemblyMonkeyFV410msBins,
    TVSDAssemblyMonkeyFIT10msBins,
    TVSDAssemblyMonkeyFFull10msBins,
    TVSDAssemblyMonkeyNV1,
    TVSDAssemblyMonkeyNV4,
    TVSDAssemblyMonkeyNIT,
    TVSDAssemblyMonkeyNFull,
    TVSDAssemblyMonkeyNV110msBins,
    TVSDAssemblyMonkeyNV410msBins,
    TVSDAssemblyMonkeyNIT10msBins,
    TVSDAssemblyMonkeyNFull10msBins,
    TVSDFullStimulusTrainSet,
    TVSDFullStimulusTestSet,
    TVSDV1StimulusTrainSet,
    TVSDV1StimulusTestSet,
    TVSDV4StimulusTrainSet,
    TVSDV4StimulusTestSet,
    TVSDITStimulusTrainSet,
    TVSDITStimulusTestSet
)
from benchmarks import BENCHMARK_REGISTRY


class TVSDFull(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyFull,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDFull"] = TVSDFull


class OnlineTVSDFull(OnlineBenchmarkScore):
    def __init__(self, model_identifier: str, layer_name: str, debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=(TVSDFullStimulusTrainSet,
                                  TVSDFullStimulusTrainSet),
            model_identifier=model_identifier,
            layer_name=layer_name,
            num_classes=0,
            stimulus_test_class=TVSDFullStimulusTestSet,
            dataloader_batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["OnlineTVSDFull"] = OnlineTVSDFull


class TVSDFullOneVsAll(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyFullOneVsAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDFullOneVsAll"] = TVSDFullOneVsAll


class TVSDV1(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyV1,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=8,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV1"] = TVSDV1


class OnlineTVSDV1(OnlineBenchmarkScore):
    def __init__(self, model_identifier: str, layer_name: str, debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=(TVSDV1StimulusTrainSet,
                                  TVSDV1StimulusTrainSet),
            model_identifier=model_identifier,
            layer_name=layer_name,
            num_classes=0,
            stimulus_test_class=TVSDV1StimulusTestSet,
            dataloader_batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["OnlineTVSDV1"] = OnlineTVSDV1


class TVSDV1OneVsAll(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyV1OneVsAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV1OneVsAll"] = TVSDV1OneVsAll


class TVSDV4(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyV4,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=8,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV4"] = TVSDV4


class OnlineTVSDV4(OnlineBenchmarkScore):
    def __init__(self, model_identifier: str, layer_name: str, debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=(TVSDV4StimulusTrainSet,
                                  TVSDV4StimulusTrainSet),
            model_identifier=model_identifier,
            layer_name=layer_name,
            num_classes=0,
            stimulus_test_class=TVSDV4StimulusTestSet,
            dataloader_batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["OnlineTVSDV4"] = OnlineTVSDV4


class TVSDV4OneVsAll(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyV4OneVsAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV4OneVsAll"] = TVSDV4OneVsAll


class TVSDIT(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyIT,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=8,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDIT"] = TVSDIT


class OnlineTVSDIT(OnlineBenchmarkScore):
    def __init__(self, model_identifier: str, layer_name: str, debug: bool = False, batch_size: int = 32):
        super().__init__(
            stimulus_train_class=(TVSDITStimulusTrainSet,
                                  TVSDITStimulusTrainSet),
            model_identifier=model_identifier,
            layer_name=layer_name,
            num_classes=0,
            stimulus_test_class=TVSDITStimulusTestSet,
            dataloader_batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["OnlineTVSDIT"] = OnlineTVSDIT


class TVSDITOneVsAll(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyITOneVsAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDITOneVsAll"] = TVSDITOneVsAll


class TVSDFull10msBins(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyFull10msBins,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDFull10msBins"] = TVSDFull10msBins


class TVSDFull10msBinsOneVsAll(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyFull10msBinsOneVsAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDFull10msBinsOneVsAll"] = TVSDFull10msBinsOneVsAll


class TVSDV110msBins(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyV110msBins,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV110msBins"] = TVSDV110msBins


class TVSDV110msBinsOneVsAll(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyV110msBinsOneVsAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV110msBinsOneVsAll"] = TVSDV110msBinsOneVsAll


class TVSDV410msBins(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyV410msBins,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV410msBins"] = TVSDV410msBins


class TVSDV410msBinsOneVsAll(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyV410msBinsOneVsAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV410msBinsOneVsAll"] = TVSDV410msBinsOneVsAll


class TVSDIT10msBins(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyIT10msBins,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDIT10msBins"] = TVSDIT10msBins


class TVSDIT10msBinsOneVsAll(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDStimulusTestSet,
            assembly_class=TVSDAssemblyIT10msBinsOneVsAll,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDIT10msBinsOneVsAll"] = TVSDIT10msBinsOneVsAll


# ------------------------------------------------------------------------------
# Monkey-to-Monkey Mapping (Same Area)
# ------------------------------------------------------------------------------

class TVSDMonkeyFV1toNV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyNV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNV1"] = TVSDMonkeyFV1toNV1


class TVSDMonkeyNV1toFV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyFV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFV1"] = TVSDMonkeyNV1toFV1


class TVSDMonkeyFV4toNV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyNV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNV4"] = TVSDMonkeyFV4toNV4


class TVSDMonkeyNV4toFV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyFV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFV4"] = TVSDMonkeyNV4toFV4


class TVSDMonkeyFITtoNIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyNIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNIT"] = TVSDMonkeyFITtoNIT


class TVSDMonkeyNITtoFIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyFIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFIT"] = TVSDMonkeyNITtoFIT


class TVSDMonkeyFFulltoNFull(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFFull,
            target_assembly_class=TVSDAssemblyMonkeyNFull,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFFulltoNFull"] = TVSDMonkeyFFulltoNFull


class TVSDMonkeyNFulltoFFull(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNFull,
            target_assembly_class=TVSDAssemblyMonkeyFFull,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNFulltoFFull"] = TVSDMonkeyNFulltoFFull


class TVSDMonkeyFV1toNV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyNV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNV4"] = TVSDMonkeyFV1toNV4


class TVSDMonkeyFV1toNIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyNIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNIT"] = TVSDMonkeyFV1toNIT


class TVSDMonkeyFV1toFV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyFV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toFV4"] = TVSDMonkeyFV1toFV4


class TVSDMonkeyFV1toFIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyFIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toFIT"] = TVSDMonkeyFV1toFIT


class TVSDMonkeyFV4toNV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyNV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNV1"] = TVSDMonkeyFV4toNV1


class TVSDMonkeyFV4toNIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyNIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNIT"] = TVSDMonkeyFV4toNIT


class TVSDMonkeyFV4toFV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyFV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toFV1"] = TVSDMonkeyFV4toFV1


class TVSDMonkeyFV4toFIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyFIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toFIT"] = TVSDMonkeyFV4toFIT


class TVSDMonkeyFITtoFV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyFV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoFV1"] = TVSDMonkeyFITtoFV1


class TVSDMonkeyFITtoFV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyFV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoFV4"] = TVSDMonkeyFITtoFV4


class TVSDMonkeyFITtoNV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyNV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNV1"] = TVSDMonkeyFITtoNV1


class TVSDMonkeyFITtoNV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyNV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNV4"] = TVSDMonkeyFITtoNV4


class TVSDMonkeyNV1toNV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyNV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toNV4"] = TVSDMonkeyNV1toNV4


class TVSDMonkeyNV1toNIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyNIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toNIT"] = TVSDMonkeyNV1toNIT


class TVSDMonkeyNV1toFV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyFV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFV4"] = TVSDMonkeyNV1toFV4


class TVSDMonkeyNV1toFIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyFIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFIT"] = TVSDMonkeyNV1toFIT


class TVSDMonkeyNV4toNV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyNV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toNV1"] = TVSDMonkeyNV4toNV1


class TVSDMonkeyNV4toNIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyNIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toNIT"] = TVSDMonkeyNV4toNIT


class TVSDMonkeyNV4toFV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyFV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFV1"] = TVSDMonkeyNV4toFV1


class TVSDMonkeyNV4toFIT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyFIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFIT"] = TVSDMonkeyNV4toFIT


class TVSDMonkeyNITtoFV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyFV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFV1"] = TVSDMonkeyNITtoFV1


class TVSDMonkeyNITtoFV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyFV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFV4"] = TVSDMonkeyNITtoFV4


class TVSDMonkeyNITtoNV1(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyNV1,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoNV1"] = TVSDMonkeyNITtoNV1


class TVSDMonkeyNITtoNV4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyNV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoNV4"] = TVSDMonkeyNITtoNV4

# ------------------------------------------------------------------------------
# Monkey-to-Monkey Mapping (Same Area, 10ms Bins)
# ------------------------------------------------------------------------------


class TVSDMonkeyFV1toNV110ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            target_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNV110ms"] = TVSDMonkeyFV1toNV110ms


class TVSDMonkeyNV1toFV110ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            target_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFV110ms"] = TVSDMonkeyNV1toFV110ms


class TVSDMonkeyFV4toNV410ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            target_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNV410ms"] = TVSDMonkeyFV4toNV410ms


class TVSDMonkeyNV4toFV410ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            target_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFV410ms"] = TVSDMonkeyNV4toFV410ms


class TVSDMonkeyFITtoNIT10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            target_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNIT10ms"] = TVSDMonkeyFITtoNIT10ms


class TVSDMonkeyNITtoFIT10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            target_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFIT10ms"] = TVSDMonkeyNITtoFIT10ms

# ------------------------------------------------------------------------------
# Monkey-to-Monkey Mapping (Cross Area, 10ms Bins)
# ------------------------------------------------------------------------------

# --- Monkey F to Monkey N ---


class TVSDMonkeyFV1toNV410ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            target_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNV410ms"] = TVSDMonkeyFV1toNV410ms


class TVSDMonkeyFV1toNIT10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            target_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNIT10ms"] = TVSDMonkeyFV1toNIT10ms


class TVSDMonkeyFV4toNV110ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            target_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNV110ms"] = TVSDMonkeyFV4toNV110ms


class TVSDMonkeyFV4toNIT10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            target_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNIT10ms"] = TVSDMonkeyFV4toNIT10ms


class TVSDMonkeyFITtoNV110ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            target_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNV110ms"] = TVSDMonkeyFITtoNV110ms


class TVSDMonkeyFITtoNV410ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            target_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNV410ms"] = TVSDMonkeyFITtoNV410ms


# --- Monkey N to Monkey F ---

class TVSDMonkeyNV1toFV410ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            target_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFV410ms"] = TVSDMonkeyNV1toFV410ms


class TVSDMonkeyNV1toFIT10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            target_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFIT10ms"] = TVSDMonkeyNV1toFIT10ms


class TVSDMonkeyNV4toFV110ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            target_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFV110ms"] = TVSDMonkeyNV4toFV110ms


class TVSDMonkeyNV4toFIT10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            target_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFIT10ms"] = TVSDMonkeyNV4toFIT10ms


class TVSDMonkeyNITtoFV110ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            target_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFV110ms"] = TVSDMonkeyNITtoFV110ms


class TVSDMonkeyNITtoFV410ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            target_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFV410ms"] = TVSDMonkeyNITtoFV410ms

# ------------------------------------------------------------------------------
# Monkey-to-Monkey Mapping (Average to 10ms Bins)
# ------------------------------------------------------------------------------

# --- Monkey F (Avg) to Monkey N (10ms) ---


class TVSDMonkeyFV1toNV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNV1AvgTo10ms"] = TVSDMonkeyFV1toNV1AvgTo10ms


class TVSDMonkeyFV1toNV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNV4AvgTo10ms"] = TVSDMonkeyFV1toNV4AvgTo10ms


class TVSDMonkeyFV1toNITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toNITAvgTo10ms"] = TVSDMonkeyFV1toNITAvgTo10ms


class TVSDMonkeyFV4toNV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNV1AvgTo10ms"] = TVSDMonkeyFV4toNV1AvgTo10ms


class TVSDMonkeyFV4toNV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNV4AvgTo10ms"] = TVSDMonkeyFV4toNV4AvgTo10ms


class TVSDMonkeyFV4toNITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toNITAvgTo10ms"] = TVSDMonkeyFV4toNITAvgTo10ms


class TVSDMonkeyFITtoNV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNV1AvgTo10ms"] = TVSDMonkeyFITtoNV1AvgTo10ms


class TVSDMonkeyFITtoNV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNV4AvgTo10ms"] = TVSDMonkeyFITtoNV4AvgTo10ms


class TVSDMonkeyFITtoNITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoNITAvgTo10ms"] = TVSDMonkeyFITtoNITAvgTo10ms


# --- Monkey N (Avg) to Monkey F (10ms) ---

class TVSDMonkeyNV1toFV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFV1AvgTo10ms"] = TVSDMonkeyNV1toFV1AvgTo10ms


class TVSDMonkeyNV1toFV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFV4AvgTo10ms"] = TVSDMonkeyNV1toFV4AvgTo10ms


class TVSDMonkeyNV1toFITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toFITAvgTo10ms"] = TVSDMonkeyNV1toFITAvgTo10ms


class TVSDMonkeyNV4toFV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFV1AvgTo10ms"] = TVSDMonkeyNV4toFV1AvgTo10ms


class TVSDMonkeyNV4toFV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFV4AvgTo10ms"] = TVSDMonkeyNV4toFV4AvgTo10ms


class TVSDMonkeyNV4toFITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toFITAvgTo10ms"] = TVSDMonkeyNV4toFITAvgTo10ms


class TVSDMonkeyNITtoFV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFV1AvgTo10ms"] = TVSDMonkeyNITtoFV1AvgTo10ms


class TVSDMonkeyNITtoFV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFV4AvgTo10ms"] = TVSDMonkeyNITtoFV4AvgTo10ms


class TVSDMonkeyNITtoFITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoFITAvgTo10ms"] = TVSDMonkeyNITtoFITAvgTo10ms


# --- Same Monkey (Cross Area) Avg to 10ms ---

class TVSDMonkeyFV1toFV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toFV4AvgTo10ms"] = TVSDMonkeyFV1toFV4AvgTo10ms


class TVSDMonkeyFV1toFITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV1,
            target_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV1toFITAvgTo10ms"] = TVSDMonkeyFV1toFITAvgTo10ms


class TVSDMonkeyFV4toFV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toFV1AvgTo10ms"] = TVSDMonkeyFV4toFV1AvgTo10ms


class TVSDMonkeyFV4toFITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFV4,
            target_assembly_class=TVSDAssemblyMonkeyFIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFV4toFITAvgTo10ms"] = TVSDMonkeyFV4toFITAvgTo10ms


class TVSDMonkeyFITtoFV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyFV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoFV1AvgTo10ms"] = TVSDMonkeyFITtoFV1AvgTo10ms


class TVSDMonkeyFITtoFV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyFIT,
            target_assembly_class=TVSDAssemblyMonkeyFV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyFITtoFV4AvgTo10ms"] = TVSDMonkeyFITtoFV4AvgTo10ms


class TVSDMonkeyNV1toNV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toNV4AvgTo10ms"] = TVSDMonkeyNV1toNV4AvgTo10ms


class TVSDMonkeyNV1toNITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV1,
            target_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV1toNITAvgTo10ms"] = TVSDMonkeyNV1toNITAvgTo10ms


class TVSDMonkeyNV4toNV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toNV1AvgTo10ms"] = TVSDMonkeyNV4toNV1AvgTo10ms


class TVSDMonkeyNV4toNITAvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNV4,
            target_assembly_class=TVSDAssemblyMonkeyNIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNV4toNITAvgTo10ms"] = TVSDMonkeyNV4toNITAvgTo10ms


class TVSDMonkeyNITtoNV1AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyNV110msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoNV1AvgTo10ms"] = TVSDMonkeyNITtoNV1AvgTo10ms


class TVSDMonkeyNITtoNV4AvgTo10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyMonkeyNIT,
            target_assembly_class=TVSDAssemblyMonkeyNV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDMonkeyNITtoNV4AvgTo10ms"] = TVSDMonkeyNITtoNV4AvgTo10ms


# ------------------------------------------------------------------------------
# Area-to-Area Mapping (Both Monkeys Combined)
# ------------------------------------------------------------------------------


class TVSD_V1_to_V4(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyV1,
            target_assembly_class=TVSDAssemblyV4,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSD_V1_to_V4"] = TVSD_V1_to_V4


class TVSD_V1_to_IT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyV1,
            target_assembly_class=TVSDAssemblyIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSD_V1_to_IT"] = TVSD_V1_to_IT


class TVSD_V4_to_IT(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyV4,
            target_assembly_class=TVSDAssemblyIT,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSD_V4_to_IT"] = TVSD_V4_to_IT

# ------------------------------------------------------------------------------
# Area-to-Area Mapping (Both Monkeys Combined, 10ms Bins)
# ------------------------------------------------------------------------------


class TVSD_V1_to_V4_10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyV110msBins,
            target_assembly_class=TVSDAssemblyV410msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSD_V1_to_V4_10ms"] = TVSD_V1_to_V4_10ms


class TVSD_V1_to_IT_10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyV110msBins,
            target_assembly_class=TVSDAssemblyIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSD_V1_to_IT_10ms"] = TVSD_V1_to_IT_10ms


class TVSD_V4_to_IT_10ms(AssemblyBenchmarkScorer):
    def __init__(self, debug: bool = False):
        super().__init__(
            source_assembly_class=TVSDAssemblyV410msBins,
            target_assembly_class=TVSDAssemblyIT10msBins,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


BENCHMARK_REGISTRY["TVSD_V4_to_IT_10ms"] = TVSD_V4_to_IT_10ms

# -----------------------------------------------------------------------------
# TNN Simulation Experiments for Vjepa 2
# -----------------------------------------------------------------------------


class TVSDFullRepeatedTest(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDRepeatedStimulusTestSet,
            assembly_class=TVSDRepeatedAssemblyFull,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDFullRepeatedTest"] = TVSDFullRepeatedTest


class TVSDV1RepeatedTest(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDRepeatedStimulusTestSet,
            assembly_class=TVSDRepeatedAssemblyV1,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV1RepeatedTest"] = TVSDV1RepeatedTest


class TVSDV4RepeatedTest(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDRepeatedStimulusTestSet,
            assembly_class=TVSDRepeatedAssemblyV4,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDV4RepeatedTest"] = TVSDV4RepeatedTest


class TVSDITRepeatedTest(BenchmarkScore):
    def __init__(self, model_identifier, layer_name, debug: bool = False, batch_size: int = 4):
        super().__init__(
            stimulus_train_class=TVSDStimulusTrainSet,
            model_identifier=model_identifier,
            layer_name=layer_name,
            stimulus_test_class=TVSDRepeatedStimulusTestSet,
            assembly_class=TVSDRepeatedAssemblyIT,
            assembly_train_kwargs={'train': True},
            assembly_test_kwargs={'train': False},
            batch_size=batch_size,
            num_workers=16,
            debug=debug
        )


BENCHMARK_REGISTRY["TVSDITRepeatedTest"] = TVSDITRepeatedTest
