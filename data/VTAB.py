"""VTAB-1k: 19 photo classification tasks in three groups.

Zhai et al. (2019), A large-scale study of representation learning with
the Visual Task Adaptation Benchmark, arXiv:1910.04867. Each task has
800 training and 200 validation photos and is scored on up to 2,000 of
its test photos. Tasks are fitted and scored one at a time.
"""
from data.behavioral import SplitPhotoDataset


class VTABNaturalStimulusTrainSet(SplitPhotoDataset):
    """Caltech101, CIFAR-100, DTD, Flowers102, Pets, SUN397, SVHN."""

    NAME = 'VTABNatural'
    FOLDER = 'vtab_natural'
    SPLIT_COLUMN = 'split_1k'


class VTABNaturalStimulusTestSet(VTABNaturalStimulusTrainSet):
    SPLITS = ('test',)


class VTABSpecializedStimulusTrainSet(SplitPhotoDataset):
    """Diabetic retinopathy, EuroSAT, PatchCamelyon, RESISC45."""

    NAME = 'VTABSpecialized'
    FOLDER = 'vtab_specialized'
    SPLIT_COLUMN = 'split_1k'


class VTABSpecializedStimulusTestSet(VTABSpecializedStimulusTrainSet):
    SPLITS = ('test',)


class VTABStructuredStimulusTrainSet(SplitPhotoDataset):
    """CLEVR count and distance, DMLab, dSprites location and orientation,
    KITTI distance, smallNORB azimuth and elevation."""

    NAME = 'VTABStructured'
    FOLDER = 'vtab_structured'
    SPLIT_COLUMN = 'split_1k'


class VTABStructuredStimulusTestSet(VTABStructuredStimulusTrainSet):
    SPLITS = ('test',)
